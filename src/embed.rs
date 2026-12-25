use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::text;

/// Shared INT8 quantized static embedding vocabulary (`7.56 MiB` for 30k×256)
/// so `StaticEmbedder` and `EmberCross` share one table in RAM with zero duplication.
pub struct QuantizedVocab {
    pub emb_q8: Vec<i8>,
    pub raw_sc: Vec<f32>,
    pub unit_sc: Vec<f32>,
    pub rows: usize,
    pub dim: usize,
}

/// Turns text into an L2-normalized vector. Implementations must be cheap enough to call
/// on every turn: no neural network runs at query time on the default path.
pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    /// L2-normalized embedding of a stored passage; all zeros when it has no known tokens.
    fn embed(&self, text: &str) -> Vec<f32>;
    /// Embedding of a query. Asymmetric models (bge) add an instruction prefix here.
    fn embed_query(&self, text: &str) -> Vec<f32> {
        self.embed(text)
    }
    /// Many passages at once; transformer embedders batch them.
    fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
    /// Many queries at once.
    fn embed_queries(&self, texts: &[String]) -> Vec<Vec<f32>> {
        texts.iter().map(|t| self.embed_query(t)).collect()
    }
    /// Slow embedders (transformers) get their passage vectors cached in the vault.
    fn slow(&self) -> bool {
        false
    }
    /// A short name, stored with cached vectors so a model change invalidates them.
    fn name(&self) -> String {
        format!("dim{}", self.dim())
    }
    /// Whether `word` (or its stem) is a known whole word in the embedder's dictionary;
    /// prevents guarded typo tolerance from ever altering real dictionary words.
    fn is_known_word(&self, _word: &str) -> bool {
        false
    }
    /// Optional vault-adaptive weighted query embedding (e.g. Smooth Inverse Frequency
    /// using live vault DF so ubiquitous boilerplate/speaker names don't hijack static norms).
    fn embed_query_weighted(&self, _text: &str, _weight: &dyn Fn(&str) -> f32) -> Option<Vec<f32>> {
        None
    }
    /// Optional per-word L2-normalized vectors for fine-grained token-level MaxSim
    /// reranking ("Static ColBERT") over the shortlist, at microsecond cost.
    fn query_word_vecs(&self, _text: &str, _max_words: usize) -> Option<Vec<(String, Vec<f32>)>> {
        None
    }
    /// Optional shared INT8 quantized vocabulary table (reused by `EmberCross` for zero RAM duplication).
    fn quantized_vocab(&self) -> Option<Arc<QuantizedVocab>> {
        None
    }
    /// Optional ordered token IDs for neural contextual reranking (`EmberCross`).
    fn tokenize_ids(&self, _text: &str) -> Option<Vec<u32>> {
        None
    }
    /// Sorted, deduplicated content token ids for a note/passage, cached lazily for
    /// microsecond `maxsim_batch` scoring.
    fn passage_tokens(&self, _text: &str) -> Option<Box<[u32]>> {
        None
    }
    /// Batched token-level ColBERT MaxSim scores in `[0, 1]` between weighted query word
    /// unit vectors `(weight, unit_vec)` and pre-tokenized candidate passages, plus an
    /// optional speaker-scoped pass `(excluded_speaker_qi, speaker_passages, speaker_out)`
    /// that reuses the same L2 token-similarity cache at near-zero extra cost (~5 µs).
    fn maxsim_batch(
        &self,
        _q_words: &[(f32, Vec<f32>)],
        _passages: &[&[u32]],
        out: &mut [f32],
        mut spk: Option<(Option<usize>, &[&[u32]], &mut [f32])>,
    ) {
        out.fill(0.0);
        if let Some((_, _, s_out)) = &mut spk {
            s_out.fill(0.0);
        }
    }
}

/// Share one loaded embedder across multiple `Tephro` vaults (e.g. multi-tenant hosting)
/// without duplicating model weights in memory.
impl<T: Embedder + ?Sized> Embedder for Arc<T> {
    fn dim(&self) -> usize {
        (**self).dim()
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        (**self).embed(text)
    }
    fn embed_query(&self, text: &str) -> Vec<f32> {
        (**self).embed_query(text)
    }
    fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        (**self).embed_batch(texts)
    }
    fn embed_queries(&self, texts: &[String]) -> Vec<Vec<f32>> {
        (**self).embed_queries(texts)
    }
    fn slow(&self) -> bool {
        (**self).slow()
    }
    fn name(&self) -> String {
        (**self).name()
    }
    fn is_known_word(&self, word: &str) -> bool {
        (**self).is_known_word(word)
    }
    fn embed_query_weighted(&self, text: &str, weight: &dyn Fn(&str) -> f32) -> Option<Vec<f32>> {
        (**self).embed_query_weighted(text, weight)
    }
    fn query_word_vecs(&self, text: &str, max_words: usize) -> Option<Vec<(String, Vec<f32>)>> {
        (**self).query_word_vecs(text, max_words)
    }
    fn quantized_vocab(&self) -> Option<Arc<QuantizedVocab>> {
        (**self).quantized_vocab()
    }
    fn tokenize_ids(&self, text: &str) -> Option<Vec<u32>> {
        (**self).tokenize_ids(text)
    }
    fn passage_tokens(&self, text: &str) -> Option<Box<[u32]>> {
        (**self).passage_tokens(text)
    }
    fn maxsim_batch(
        &self,
        q_words: &[(f32, Vec<f32>)],
        passages: &[&[u32]],
        out: &mut [f32],
        spk: Option<(Option<usize>, &[&[u32]], &mut [f32])>,
    ) {
        (**self).maxsim_batch(q_words, passages, out, spk)
    }
}

/// BERT WordPiece tokenization from a Hugging Face `tokenizer.json` (uncased BERT
/// normalization: lowercase, strip accents, split punctuation and CJK).
pub struct WordPiece {
    vocab: HashMap<String, u32>,
    pub unk: Option<u32>,
}

impl WordPiece {
    pub fn load(path: &Path) -> Result<Self> {
        let tok: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?;
        Self::from_json(&tok)
    }

    pub fn from_json(tok: &serde_json::Value) -> Result<Self> {
        let model = &tok["model"];
        if model["type"] != "WordPiece" {
            bail!("unsupported tokenizer type {:?}; expected WordPiece", model["type"]);
        }
        if model["continuing_subword_prefix"] != "##" {
            bail!("unsupported subword prefix {:?}", model["continuing_subword_prefix"]);
        }
        let vocab: HashMap<String, u32> = model["vocab"]
            .as_object()
            .context("tokenizer vocab missing")?
            .iter()
            .filter_map(|(k, v)| v.as_u64().map(|id| (k.clone(), id as u32)))
            .collect();
        let unk = model["unk_token"].as_str().and_then(|u| vocab.get(u).copied());
        Ok(Self { vocab, unk })
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn max_id(&self) -> u32 {
        self.vocab.values().copied().max().unwrap_or(0)
    }

    /// Token ids, at most `max` of them. Words that can't be split become `[UNK]` when
    /// `keep_unk` is set, and are dropped otherwise (Model2Vec drops them).
    pub fn tokenize(&self, t: &str, max: usize, keep_unk: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(t.len() / 4 + 4);
        let expanded = text::expand_oov_camel(t, |w| self.vocab.contains_key(w));
        let norm = text::normalize(&expanded);
        let mut sub_buf = String::with_capacity(64);
        bert_pretokenize_each(&norm, |word| {
            if ids.len() >= max {
                return;
            }
            if !self.wordpiece_buf(word, &mut ids, &mut sub_buf) && keep_unk {
                ids.extend(self.unk);
            }
        });
        if ids.len() > max {
            ids.truncate(max);
        }
        ids
    }

    fn wordpiece(&self, word: &str, out: &mut Vec<u32>) -> bool {
        let mut sub_buf = String::new();
        self.wordpiece_buf(word, out, &mut sub_buf)
    }

    fn wordpiece_buf(&self, word: &str, out: &mut Vec<u32>, buf: &mut String) -> bool {
        if word.len() <= 100 {
            if let Some(&id) = self.vocab.get(word) {
                out.push(id);
                return true;
            }
        }
        if word.chars().count() > 100 {
            return false;
        }
        let orig_len = out.len();
        let mut start = 0usize;
        let len = word.len();
        while start < len {
            let mut end = len;
            let mut found = None;
            while start < end {
                let id_opt = if start == 0 {
                    self.vocab.get(&word[start..end]).copied()
                } else {
                    buf.clear();
                    buf.push_str("##");
                    buf.push_str(&word[start..end]);
                    self.vocab.get(buf.as_str()).copied()
                };
                if let Some(id) = id_opt {
                    found = Some(id);
                    break;
                }
                end -= 1;
                while end > start && !word.is_char_boundary(end) {
                    end -= 1;
                }
            }
            match found {
                Some(id) => {
                    out.push(id);
                    start = end;
                }
                None => {
                    out.truncate(orig_len);
                    return false;
                }
            }
        }
        true
    }
}

/// Pure-Rust SentencePiece / Hugging Face `Unigram` Viterbi tokenizer, enabling
/// multilingual static Model2Vec models (e.g. `potion-multilingual-128M`) across 100+
/// languages without C++ or Python dependencies.
pub struct Unigram {
    pieces: HashMap<String, (u32, f32)>,
    max_piece_bytes: usize,
    max_id: u32,
    unk: Option<u32>,
    lowercase: bool,
}

impl Unigram {
    pub fn from_json(tok: &serde_json::Value) -> Result<Self> {
        let model = &tok["model"];
        if model["type"] != "Unigram" {
            bail!("unsupported tokenizer type {:?}; expected Unigram", model["type"]);
        }
        let arr = model["vocab"].as_array().context("Unigram vocab array missing")?;
        let mut pieces = HashMap::with_capacity(arr.len());
        let mut max_piece_bytes = 1usize;
        for (i, item) in arr.iter().enumerate() {
            let pair = item.as_array().context("Unigram vocab entry must be [piece, score]")?;
            let piece = pair.first().and_then(|v| v.as_str()).context("piece string")?;
            let score = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(-10.0) as f32;
            max_piece_bytes = max_piece_bytes.max(piece.len());
            pieces.insert(piece.to_string(), (i as u32, score));
        }
        let unk = model["unk_id"].as_u64().map(|u| u as u32);
        let norm_str = tok["normalizer"].to_string();
        let lowercase = norm_str.contains("\"lowercase\":true") || norm_str.contains("\"Lowercase\"");
        let max_id = arr.len().saturating_sub(1) as u32;
        Ok(Self { pieces, max_piece_bytes, max_id, unk, lowercase })
    }

    pub fn max_id(&self) -> u32 {
        self.max_id
    }

    pub fn tokenize(&self, t: &str, max: usize, keep_unk: bool) -> Vec<u32> {
        use unicode_normalization::UnicodeNormalization;
        let normalized: String = if self.lowercase {
            t.nfkc().collect::<String>().to_lowercase()
        } else {
            t.nfkc().collect()
        };
        let mut out = Vec::new();
        for word in normalized.split_whitespace() {
            if word.is_empty() {
                continue;
            }
            let chunk = format!("\u{2581}{word}");
            self.viterbi(&chunk, keep_unk, &mut out);
            if out.len() >= max {
                out.truncate(max);
                break;
            }
        }
        out
    }

    fn viterbi(&self, s: &str, keep_unk: bool, out: &mut Vec<u32>) {
        let n = s.len();
        if n == 0 {
            return;
        }
        // best[byte_pos] = (score, prev_byte_pos, token_id, is_unk)
        let mut best: Vec<Option<(f32, usize, u32, bool)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, 0, false));

        for pos in 0..n {
            if !s.is_char_boundary(pos) {
                continue;
            }
            let Some((base_score, _, _, _)) = best[pos] else { continue };
            let limit = (pos + self.max_piece_bytes).min(n);
            let mut matched_any = false;
            for ch in s[pos..limit].char_indices() {
                let end = pos + ch.0 + ch.1.len_utf8();
                if let Some(&(id, score)) = self.pieces.get(&s[pos..end]) {
                    matched_any = true;
                    let cand = base_score + score;
                    if best[end].is_none_or(|b| cand > b.0) {
                        best[end] = Some((cand, pos, id, false));
                    }
                }
            }
            if !matched_any {
                let step = s[pos..].chars().next().map_or(1, char::len_utf8);
                let end = pos + step;
                let cand = base_score - 100.0;
                if best[end].is_none_or(|b| cand > b.0) {
                    best[end] = Some((cand, pos, self.unk.unwrap_or(0), true));
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let Some((_, prev, id, is_unk)) = best[cur] else { break };
            if !is_unk {
                rev.push(id);
            } else if keep_unk {
                if let Some(u) = self.unk {
                    rev.push(u);
                }
            }
            cur = prev;
        }
        rev.reverse();
        out.extend(rev);
    }
}

enum StaticTokenizer {
    WordPiece(WordPiece),
    Unigram(Unigram),
}

impl StaticTokenizer {
    fn load(path: &Path) -> Result<Self> {
        let tok: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?;
        match tok["model"]["type"].as_str() {
            Some("WordPiece") => Ok(Self::WordPiece(WordPiece::from_json(&tok)?)),
            Some("Unigram") => Ok(Self::Unigram(Unigram::from_json(&tok)?)),
            other => bail!("unsupported tokenizer type {other:?}; expected WordPiece or Unigram"),
        }
    }

    fn max_id(&self) -> u32 {
        match self {
            Self::WordPiece(wp) => wp.max_id(),
            Self::Unigram(ug) => ug.max_id(),
        }
    }

    fn tokenize(&self, t: &str, max: usize) -> Vec<u32> {
        match self {
            Self::WordPiece(wp) => wp.tokenize(t, max, false),
            Self::Unigram(ug) => ug.tokenize(t, max, false),
        }
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Feature-hashing embedder over words and character trigrams. Needs no model files, so
/// it backs the tests and the synthetic benchmark. It is lexical, not semantic.
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim }
    }

    fn add(&self, v: &mut [f32], bytes: &[u8], weight: f32) {
        let h = fnv1a(bytes);
        let i = (h % self.dim as u64) as usize;
        let sign = if h >> 63 == 1 { -1.0 } else { 1.0 };
        v[i] += sign * weight;
    }
}

impl Embedder for HashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, t: &str) -> Vec<f32> {
        let mut v = vec![0.0; self.dim];
        for w in text::words(t) {
            self.add(&mut v, w.as_bytes(), 1.0);
            let padded: Vec<char> = format!("#{w}#").chars().collect();
            for tri in padded.windows(3) {
                let s: String = tri.iter().collect();
                self.add(&mut v, s.as_bytes(), 0.4);
            }
        }
        l2_normalize(&mut v);
        v
    }

    fn name(&self) -> String {
        format!("hash-{}", self.dim)
    }
}

const MAXSIM_Q: usize = 16;

/// Generation-stamped per-token dot-product cache (`u8` quantized `[0, 1]` cosines,
/// ~470 KB total so it stays hot in L2 cache across the shortlist).
#[derive(Default)]
struct MaxSimScratch {
    gen: u32,
    seen_gen: Vec<u32>,
    sims: Vec<u8>,
}

/// Model2Vec static embeddings (e.g. `potion-base-8M` WordPiece or
/// `potion-multilingual-128M` Unigram): subword tokens, then the mean of their rows,
/// Model2Vec / Potion-style static embedder: tokenize, lookup, mean-pool in `int8`
/// (`emb_q8`, 4x smaller than `f32` so the entire table fits in L3 cache and cuts
/// peak RAM by >30 MiB), then L2 normalize.
pub struct StaticEmbedder {
    tok: StaticTokenizer,
    vocab: Arc<QuantizedVocab>,
    rows: usize,
    dim: usize,
    max_tokens: usize,
    label: String,
}

impl StaticEmbedder {
    pub fn load(dir: &Path) -> Result<Self> {
        let tok = StaticTokenizer::load(&dir.join("tokenizer.json"))?;
        let (emb_q8, row_raw_scale, row_qscale, rows, dim) =
            read_safetensors_q8(&dir.join("model.safetensors"), "embeddings")?;
        if tok.max_id() as usize >= rows {
            bail!("vocab id {} exceeds embedding rows {rows}", tok.max_id());
        }
        let base = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "model2vec".into());
        Ok(Self {
            tok,
            vocab: Arc::new(QuantizedVocab {
                emb_q8,
                raw_sc: row_raw_scale,
                unit_sc: row_qscale,
                rows,
                dim,
            }),
            rows,
            dim,
            max_tokens: 512,
            label: format!("static-{base}-{dim}"),
        })
    }

    #[inline]
    fn add_row(&self, id: u32, dst: &mut [f32]) {
        self.add_row_scaled(id, 1.0, dst);
    }

    #[inline]
    fn add_row_scaled(&self, id: u32, weight: f32, dst: &mut [f32]) {
        let r = id as usize;
        let scale = self.vocab.raw_sc[r] * weight;
        if scale == 0.0 {
            return;
        }
        let row = &self.vocab.emb_q8[r * self.dim..(r + 1) * self.dim];
        for (a, &q) in dst.iter_mut().zip(row) {
            *a += (q as f32) * scale;
        }
    }

    pub fn tokenize(&self, t: &str) -> Vec<u32> {
        self.tok.tokenize(t, self.max_tokens)
    }

    #[inline]
    fn word_ids(&self, w: &str, out: &mut Vec<u32>) {
        out.clear();
        match &self.tok {
            StaticTokenizer::WordPiece(wp) => {
                wp.wordpiece(w, out);
            }
            StaticTokenizer::Unigram(ug) => {
                let chunk = format!("\u{2581}{w}");
                ug.viterbi(&chunk, false, out);
            }
        }
    }
}

thread_local! {
    static TLS_MAXSIM: std::cell::RefCell<MaxSimScratch> = std::cell::RefCell::new(MaxSimScratch::default());
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot1_i8_i16_avx2(row: &[i8], q: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let len = row.len().min(q.len());
    let mut i = 0usize;
    let rp = row.as_ptr();
    let qp = q.as_ptr();
    while i + 32 <= len {
        let r0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i) as *const __m128i));
        let r1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i + 16) as *const __m128i));
        let q0 = _mm256_loadu_si256(qp.add(i) as *const __m256i);
        let q1 = _mm256_loadu_si256(qp.add(i + 16) as *const __m256i);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(r0, q0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(r1, q1));
        i += 32;
    }
    let sum256 = _mm256_add_epi32(acc0, acc1);
    let hi = _mm256_extracti128_si256(sum256, 1);
    let lo = _mm256_castsi256_si128(sum256);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(s128, 0b_01_00_11_10);
    let s64 = _mm_add_epi32(s128, shuf);
    let shuf2 = _mm_shuffle_epi32(s64, 0b_00_00_00_01);
    let mut total = _mm_cvtsi128_si32(_mm_add_epi32(s64, shuf2));
    while i < len {
        total += *rp.add(i) as i32 * *qp.add(i) as i32;
        i += 1;
    }
    total
}

/// Fused 4-way AVX2 dot product: loads & sign-extends `row` (`i8 -> i16`) ONCE and
/// multiplies against 4 pre-widened `i16` query vectors simultaneously (~3x faster MaxSim).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_i8_i16_avx2(row: &[i8], q0: &[i16], q1: &[i16], q2: &[i16], q3: &[i16]) -> [i32; 4] {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let len = row.len();
    let mut i = 0usize;
    let rp = row.as_ptr();
    let p0 = q0.as_ptr();
    let p1 = q1.as_ptr();
    let p2 = q2.as_ptr();
    let p3 = q3.as_ptr();
    while i + 32 <= len {
        let r0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i) as *const __m128i));
        let r1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i + 16) as *const __m128i));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(r0, _mm256_loadu_si256(p0.add(i) as *const __m256i)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(r0, _mm256_loadu_si256(p1.add(i) as *const __m256i)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(r0, _mm256_loadu_si256(p2.add(i) as *const __m256i)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(r0, _mm256_loadu_si256(p3.add(i) as *const __m256i)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(r1, _mm256_loadu_si256(p0.add(i + 16) as *const __m256i)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(r1, _mm256_loadu_si256(p1.add(i + 16) as *const __m256i)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(r1, _mm256_loadu_si256(p2.add(i + 16) as *const __m256i)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(r1, _mm256_loadu_si256(p3.add(i + 16) as *const __m256i)));
        i += 32;
    }
    while i + 16 <= len {
        let r = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(i) as *const __m128i));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(r, _mm256_loadu_si256(p0.add(i) as *const __m256i)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(r, _mm256_loadu_si256(p1.add(i) as *const __m256i)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(r, _mm256_loadu_si256(p2.add(i) as *const __m256i)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(r, _mm256_loadu_si256(p3.add(i) as *const __m256i)));
        i += 16;
    }
    let hsum = |v: __m256i| -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b_01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b_00_00_00_01)))
    };
    let mut out = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while i < len {
        let rv = *rp.add(i) as i32;
        out[0] += rv * *p0.add(i) as i32;
        out[1] += rv * *p1.add(i) as i32;
        out[2] += rv * *p2.add(i) as i32;
        out[3] += rv * *p3.add(i) as i32;
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let len = a.len().min(b.len());
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 32 <= len {
        let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(i) as *const __m128i));
        let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(i) as *const __m128i));
        let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(i + 16) as *const __m128i));
        let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(i + 16) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
        i += 32;
    }
    let sum256 = _mm256_add_epi32(acc0, acc1);
    let hi = _mm256_extracti128_si256(sum256, 1);
    let lo = _mm256_castsi256_si128(sum256);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(s128, 0b_01_00_11_10);
    let s64 = _mm_add_epi32(s128, shuf);
    let shuf2 = _mm_shuffle_epi32(s64, 0b_00_00_00_01);
    let mut total = _mm_cvtsi128_si32(_mm_add_epi32(s64, shuf2));
    while i < len {
        total += *ap.add(i) as i32 * *bp.add(i) as i32;
        i += 1;
    }
    total
}

#[allow(dead_code)]
#[inline]
pub(crate) fn dot_i8_fast(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    dot_i8_16(a, b)
}

#[inline]
fn dot_i8_16(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = [0i32; 16];
    let ca = a.chunks_exact(16);
    let cb = b.chunks_exact(16);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] as i32 * y[i] as i32;
        }
    }
    let mut s: i32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += *x as i32 * *y as i32;
    }
    s
}

impl Embedder for StaticEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, t: &str) -> Vec<f32> {
        let mut v = vec![0.0; self.dim];
        for id in self.tokenize(t) {
            self.add_row(id, &mut v);
        }
        l2_normalize(&mut v);
        v
    }

    fn name(&self) -> String {
        self.label.clone()
    }

    fn is_known_word(&self, word: &str) -> bool {
        match &self.tok {
            StaticTokenizer::WordPiece(wp) => {
                if wp.vocab.contains_key(word) {
                    return true;
                }
                let st = text::stem(word);
                st != word && wp.vocab.contains_key(&st)
            }
            StaticTokenizer::Unigram(ug) => ug.pieces.contains_key(&format!("\u{2581}{word}")),
        }
    }

    fn embed_query_weighted(&self, t: &str, weight: &dyn Fn(&str) -> f32) -> Option<Vec<f32>> {
        let mut v = vec![0.0f32; self.dim];
        let mut ids = Vec::with_capacity(8);
        let mut count = 0usize;
        let expanded = match &self.tok {
            StaticTokenizer::WordPiece(wp) => text::expand_oov_camel(t, |w| wp.vocab.contains_key(w)),
            StaticTokenizer::Unigram(_) => std::borrow::Cow::Borrowed(t),
        };
        let lowered = text::normalize(&expanded);
        bert_pretokenize_each(&lowered, |tok| {
            if count >= self.max_tokens {
                return;
            }
            let wt = if tok.chars().any(|c| c.is_alphanumeric()) {
                weight(tok)
            } else {
                0.15
            };
            if wt <= 0.0 {
                return;
            }
            self.word_ids(tok, &mut ids);
            for &id in &ids {
                if count >= self.max_tokens {
                    break;
                }
                self.add_row_scaled(id, wt, &mut v);
                count += 1;
            }
        });
        if count == 0 {
            return None;
        }
        l2_normalize(&mut v);
        Some(v)
    }

    fn query_word_vecs(&self, t: &str, max_words: usize) -> Option<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::new();
        let mut ids = Vec::with_capacity(8);
        let mut words = text::words(t);
        words.extend(text::hyphen_compounds(t));
        words.extend(text::identifier_parts(t));
        for w in words {
            if w.len() < 2 {
                continue;
            }
            self.word_ids(&w, &mut ids);
            if ids.is_empty() {
                continue;
            }
            let mut vec = vec![0.0f32; self.dim];
            for &id in &ids {
                self.add_row(id, &mut vec);
            }
            l2_normalize(&mut vec);
            if vec.iter().any(|x| *x != 0.0) {
                out.push((w, vec));
                if out.len() >= max_words {
                    break;
                }
            }
        }
        Some(out)
    }

    fn quantized_vocab(&self) -> Option<Arc<QuantizedVocab>> {
        Some(Arc::clone(&self.vocab))
    }

    fn tokenize_ids(&self, t: &str) -> Option<Vec<u32>> {
        Some(self.tokenize(t))
    }

    fn passage_tokens(&self, t: &str) -> Option<Box<[u32]>> {
        let mut ids = Vec::with_capacity(64);
        let mut tmp = Vec::with_capacity(6);
        let mut words = text::words(t);
        words.extend(text::hyphen_compounds(t));
        words.extend(text::identifier_parts(t));
        for w in words {
            if w.len() < 2 {
                continue;
            }
            self.word_ids(&w, &mut tmp);
            ids.extend_from_slice(&tmp);
            if ids.len() >= self.max_tokens {
                ids.truncate(self.max_tokens);
                break;
            }
        }
        ids.sort_unstable();
        ids.dedup();
        Some(ids.into_boxed_slice())
    }

    fn maxsim_batch(
        &self,
        q_words: &[(f32, Vec<f32>)],
        passages: &[&[u32]],
        out: &mut [f32],
        spk: Option<(Option<usize>, &[&[u32]], &mut [f32])>,
    ) {
        let nq = q_words.len().min(MAXSIM_Q);
        if nq == 0 || passages.is_empty() {
            out.fill(0.0);
            if let Some((_, _, s_out)) = spk {
                s_out.fill(0.0);
            }
            return;
        }
        let dim = self.dim;
        // Stack-allocated pre-widened `i16` query codes for 256d (8 KB, stays in L1 cache)
        // plus `i8` fallback for non-AVX2 platforms.
        let mut q_i16_stack = [0i16; MAXSIM_Q * 256];
        let mut q_i16_heap: Vec<i16> = Vec::new();
        let q_i16: &mut [i16] = if nq * dim <= q_i16_stack.len() {
            &mut q_i16_stack[..nq * dim]
        } else {
            q_i16_heap.resize(nq * dim, 0);
            &mut q_i16_heap
        };
        let mut q_stack = [0i8; MAXSIM_Q * 256];
        let mut q_heap: Vec<i8> = Vec::new();
        let q_codes: &mut [i8] = if nq * dim <= q_stack.len() {
            &mut q_stack[..nq * dim]
        } else {
            q_heap.resize(nq * dim, 0);
            &mut q_heap
        };
        let mut q_scales = [0.0f32; MAXSIM_Q];
        for (qi, (_, qv)) in q_words[..nq].iter().enumerate() {
            let max_abs = qv.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            if max_abs > 1e-12 {
                let inv_max = 127.0 / max_abs;
                let dst = &mut q_codes[qi * dim..(qi + 1) * dim];
                let dst16 = &mut q_i16[qi * dim..(qi + 1) * dim];
                for ((d, d16), &val) in dst.iter_mut().zip(dst16.iter_mut()).zip(qv) {
                    let qv_i8 = (val * inv_max).round().clamp(-127.0, 127.0) as i8;
                    *d = qv_i8;
                    *d16 = qv_i8 as i16;
                }
                q_scales[qi] = max_abs / 127.0;
            }
        }

        TLS_MAXSIM.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.seen_gen.len() < self.rows {
                sc.seen_gen.resize(self.rows, 0);
                sc.sims.resize(self.rows * MAXSIM_Q, 0);
            }
            sc.gen = sc.gen.wrapping_add(1);
            if sc.gen == 0 {
                sc.seen_gen.fill(0);
                sc.gen = 1;
            }
            let gen = sc.gen;

            #[cfg(target_arch = "x86_64")]
            let has_avx2 = is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let has_avx2 = false;

            let mut score_slice = |toks: &[u32], best: &mut [u8; MAXSIM_Q]| {
                #[cfg(target_arch = "x86_64")]
                let mut best_v = unsafe { std::arch::x86_64::_mm_setzero_si128() };
                for &id in toks {
                    let slot = id as usize;
                    let base = slot * MAXSIM_Q;
                    if sc.seen_gen[slot] != gen {
                        sc.seen_gen[slot] = gen;
                        let r_scale = self.vocab.unit_sc[slot];
                        if r_scale > 0.0 {
                            let row = &self.vocab.emb_q8[slot * dim..(slot + 1) * dim];
                            #[cfg(target_arch = "x86_64")]
                            if has_avx2 {
                                let mut qi = 0usize;
                                while qi + 4 <= nq {
                                    let dots = unsafe {
                                        dot4_i8_i16_avx2(
                                            row,
                                            &q_i16[qi * dim..(qi + 1) * dim],
                                            &q_i16[(qi + 1) * dim..(qi + 2) * dim],
                                            &q_i16[(qi + 2) * dim..(qi + 3) * dim],
                                            &q_i16[(qi + 3) * dim..(qi + 4) * dim],
                                        )
                                    };
                                    for lane in 0..4 {
                                        let cos = (dots[lane] as f32) * (r_scale * q_scales[qi + lane]);
                                        sc.sims[base + qi + lane] = (cos.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    }
                                    qi += 4;
                                }
                                while qi < nq {
                                    let dot = unsafe { dot1_i8_i16_avx2(row, &q_i16[qi * dim..(qi + 1) * dim]) };
                                    let cos = (dot as f32) * (r_scale * q_scales[qi]);
                                    sc.sims[base + qi] = (cos.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    qi += 1;
                                }
                            } else {
                                for qi in 0..nq {
                                    let q_row = &q_codes[qi * dim..(qi + 1) * dim];
                                    let cos = (dot_i8_16(q_row, row) as f32) * (r_scale * q_scales[qi]);
                                    sc.sims[base + qi] = (cos.clamp(0.0, 1.0) * 255.0).round() as u8;
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            for qi in 0..nq {
                                let q_row = &q_codes[qi * dim..(qi + 1) * dim];
                                let cos = (dot_i8_16(q_row, row) as f32) * (r_scale * q_scales[qi]);
                                sc.sims[base + qi] = (cos.clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                        } else {
                            sc.sims[base..base + MAXSIM_Q].fill(0);
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        let cv = std::arch::x86_64::_mm_loadu_si128(sc.sims.as_ptr().add(base) as *const std::arch::x86_64::__m128i);
                        best_v = std::arch::x86_64::_mm_max_epu8(best_v, cv);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let cached = &sc.sims[base..base + nq];
                        for qi in 0..nq {
                            if cached[qi] > best[qi] {
                                best[qi] = cached[qi];
                            }
                        }
                    }
                }
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    std::arch::x86_64::_mm_storeu_si128(best.as_mut_ptr() as *mut std::arch::x86_64::__m128i, best_v);
                }
            };

            let spk_meta = spk.map(|(excl_qi, spk_passages, s_out)| {
                let rem_w: f32 = q_words[..nq]
                    .iter()
                    .enumerate()
                    .filter(|&(qi, _)| Some(qi) != excl_qi)
                    .map(|(_, (w, _))| *w)
                    .sum();
                (excl_qi, spk_passages, s_out, rem_w)
            });

            if let Some((excl_qi, spk_passages, s_out, rem_w)) = spk_meta {
                let inv_rem = if rem_w > 1e-6 { 1.0 / (rem_w * 255.0) } else { 0.0 };
                for (pi, &toks) in passages.iter().enumerate() {
                    let mut best = [0u8; MAXSIM_Q];
                    if toks.is_empty() {
                        out[pi] = 0.0;
                    } else {
                        score_slice(toks, &mut best);
                        out[pi] = q_words[..nq]
                            .iter()
                            .enumerate()
                            .map(|(qi, (w, _))| w * (best[qi] as f32 * (1.0 / 255.0)))
                            .sum();
                    }
                    if inv_rem == 0.0 {
                        s_out[pi] = 0.0;
                        continue;
                    }
                    let stoks = spk_passages[pi];
                    if stoks.is_empty() {
                        s_out[pi] = 0.0;
                    } else if stoks.as_ptr() == toks.as_ptr() && stoks.len() == toks.len() {
                        // Zero-cost single-pass reuse for single-speaker dialogue notes!
                        s_out[pi] = q_words[..nq]
                            .iter()
                            .enumerate()
                            .filter(|&(qi, _)| Some(qi) != excl_qi)
                            .map(|(qi, (w, _))| w * (best[qi] as f32))
                            .sum::<f32>()
                            * inv_rem;
                    } else {
                        let mut sbest = [0u8; MAXSIM_Q];
                        score_slice(stoks, &mut sbest);
                        s_out[pi] = q_words[..nq]
                            .iter()
                            .enumerate()
                            .filter(|&(qi, _)| Some(qi) != excl_qi)
                            .map(|(qi, (w, _))| w * (sbest[qi] as f32))
                            .sum::<f32>()
                            * inv_rem;
                    }
                }
            } else {
                for (pi, &toks) in passages.iter().enumerate() {
                    if toks.is_empty() {
                        out[pi] = 0.0;
                        continue;
                    }
                    let mut best = [0u8; MAXSIM_Q];
                    score_slice(toks, &mut best);
                    out[pi] = q_words[..nq]
                        .iter()
                        .enumerate()
                        .map(|(qi, (w, _))| w * (best[qi] as f32 * (1.0 / 255.0)))
                        .sum();
                }
            }
        });
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// Zero-allocation BERT pre-tokenization iterator yielding `&str` slices directly.
pub(crate) fn bert_pretokenize_each(s: &str, mut emit: impl FnMut(&str)) {
    let mut start: Option<usize> = None;
    for (idx, c) in s.char_indices() {
        if c.is_whitespace() || c.is_control() {
            if let Some(st) = start.take() {
                emit(&s[st..idx]);
            }
        } else if is_cjk(c) || (!c.is_alphanumeric() && c != '\u{200d}') {
            if let Some(st) = start.take() {
                emit(&s[st..idx]);
            }
            emit(&s[idx..idx + c.len_utf8()]);
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(st) = start {
        emit(&s[st..]);
    }
}

/// BERT pre-tokenization: split on whitespace, and make every punctuation and CJK
/// character its own token.
#[allow(dead_code)]
pub(crate) fn bert_pretokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    bert_pretokenize_each(s, |tok| out.push(tok.to_string()));
    out
}

/// Stream-read a 2-D embedding tensor from safetensors directly into per-row quantized `i8`
/// without holding a full `f32` table or raw file buffer in RAM. Supports `F32`, `F16`, and
/// pre-quantized `I8` (with optional `row_scales` 1-D `F32`/`F16` tensor) on disk.
pub fn read_safetensors_q8(
    path: &Path,
    name: &str,
) -> Result<(Vec<i8>, Vec<f32>, Vec<f32>, usize, usize)> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let file = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut r = BufReader::with_capacity(64 * 1024, file);
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf).with_context(|| format!("{} is too short", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    r.read_exact(&mut header_bytes)?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let entry = header.get(name).with_context(|| format!("tensor {name} not found"))?;
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .filter_map(|v| v.as_u64().map(|x| x as usize))
        .collect();
    if shape.len() != 2 {
        bail!("tensor {name} has shape {shape:?}, expected 2-D");
    }
    let (rows, dim) = (shape[0], shape[1]);
    let offsets: Vec<u64> = entry["data_offsets"]
        .as_array()
        .context("data_offsets")?
        .iter()
        .filter_map(|v| v.as_u64())
        .collect();
    if offsets.len() != 2 {
        bail!("tensor {name}: invalid data_offsets");
    }
    let data_base = 8u64 + header_len as u64;
    let dtype = entry["dtype"].as_str();
    let mut emb_q8 = vec![0i8; rows * dim];
    let mut row_raw_scale = vec![0.0f32; rows];
    let mut row_unit_scale = vec![0.0f32; rows];

    match dtype {
        Some("I8") => {
            let expected = (rows * dim) as u64;
            if offsets[1] - offsets[0] != expected {
                bail!("tensor {name}: byte len mismatch for I8 shape {shape:?}");
            }
            r.seek(SeekFrom::Start(data_base + offsets[0]))?;
            let raw_bytes = unsafe {
                std::slice::from_raw_parts_mut(emb_q8.as_mut_ptr() as *mut u8, emb_q8.len())
            };
            r.read_exact(raw_bytes)?;
            // Optional per-row scales tensor ("row_scales"); defaults to 1/127 when absent.
            if let Some(sc) = header.get("row_scales") {
                let sc_off: Vec<u64> = sc["data_offsets"]
                    .as_array()
                    .context("row_scales offsets")?
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .collect();
                r.seek(SeekFrom::Start(data_base + sc_off[0]))?;
                let mut sc_buf = vec![0u8; (sc_off[1] - sc_off[0]) as usize];
                r.read_exact(&mut sc_buf)?;
                match sc["dtype"].as_str() {
                    Some("F32") => {
                        for (dst, c) in row_raw_scale.iter_mut().zip(sc_buf.chunks_exact(4)) {
                            *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                    }
                    Some("F16") => {
                        for (dst, c) in row_raw_scale.iter_mut().zip(sc_buf.chunks_exact(2)) {
                            *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        }
                    }
                    other => bail!("unsupported row_scales dtype {other:?}"),
                }
            } else {
                row_raw_scale.fill(1.0 / 127.0);
            }
            for r_idx in 0..rows {
                let qrow = &emb_q8[r_idx * dim..(r_idx + 1) * dim];
                let sq: i64 = qrow.iter().map(|&x| (x as i64) * (x as i64)).sum();
                if sq > 0 {
                    row_unit_scale[r_idx] = 1.0 / (sq as f32).sqrt();
                }
            }
        }
        Some("F32") | Some("F16") => {
            let bpe = if dtype == Some("F32") { 4usize } else { 2usize };
            if offsets[1] - offsets[0] != (rows * dim * bpe) as u64 {
                bail!("tensor {name}: byte len mismatch for {dtype:?} shape {shape:?}");
            }
            r.seek(SeekFrom::Start(data_base + offsets[0]))?;
            let chunk_rows = 128usize.min(rows.max(1));
            let mut buf = vec![0u8; chunk_rows * dim * bpe];
            let mut row_f32 = vec![0.0f32; dim];
            let mut row_idx = 0usize;
            while row_idx < rows {
                let take = chunk_rows.min(rows - row_idx);
                let slice = &mut buf[..take * dim * bpe];
                r.read_exact(slice)?;
                for local in 0..take {
                    let raw = &slice[local * dim * bpe..(local + 1) * dim * bpe];
                    let mut norm_sq = 0.0f32;
                    let mut max_abs = 0.0f32;
                    if bpe == 4 {
                        for (dst, c) in row_f32.iter_mut().zip(raw.chunks_exact(4)) {
                            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            *dst = v;
                            norm_sq += v * v;
                            max_abs = max_abs.max(v.abs());
                        }
                    } else {
                        for (dst, c) in row_f32.iter_mut().zip(raw.chunks_exact(2)) {
                            let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            *dst = v;
                            norm_sq += v * v;
                            max_abs = max_abs.max(v.abs());
                        }
                    }
                    let norm = norm_sq.sqrt();
                    let g = row_idx + local;
                    if norm > 1e-12 && max_abs > 1e-12 {
                        let inv_max = 127.0 / max_abs;
                        let dst = &mut emb_q8[g * dim..(g + 1) * dim];
                        for (d, &val) in dst.iter_mut().zip(&row_f32) {
                            *d = (val * inv_max).round().clamp(-127.0, 127.0) as i8;
                        }
                        row_raw_scale[g] = max_abs / 127.0;
                        row_unit_scale[g] = max_abs / (norm * 127.0);
                    }
                }
                row_idx += take;
            }
        }
        other => bail!("unsupported dtype {other:?}"),
    }
    Ok((emb_q8, row_raw_scale, row_unit_scale, rows, dim))
}

/// Read one 2-D tensor from a safetensors file as f32 (F32 or F16 on disk).
pub fn read_safetensors_f32(path: &Path, name: &str) -> Result<(Vec<f32>, usize, usize)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() < 8 {
        bail!("{} is too short", path.display());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len])?;
    let entry = header.get(name).with_context(|| format!("tensor {name} not found"))?;
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .filter_map(|v| v.as_u64().map(|x| x as usize))
        .collect();
    if shape.len() != 2 {
        bail!("tensor {name} has shape {shape:?}, expected 2-D");
    }
    let offsets: Vec<usize> = entry["data_offsets"]
        .as_array()
        .context("data_offsets")?
        .iter()
        .filter_map(|v| v.as_u64().map(|x| x as usize))
        .collect();
    let data = &bytes[8 + header_len + offsets[0]..8 + header_len + offsets[1]];
    let values: Vec<f32> = match entry["dtype"].as_str() {
        Some("F32") => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Some("F16") => data.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        Some("I8") => {
            let (rows, dim) = (shape[0], shape[1]);
            let mut scales = vec![1.0f32 / 127.0; rows];
            if let Some(sc) = header.get("row_scales") {
                let sc_off: Vec<usize> = sc["data_offsets"]
                    .as_array()
                    .context("row_scales offsets")?
                    .iter()
                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                    .collect();
                let sc_data = &bytes[8 + header_len + sc_off[0]..8 + header_len + sc_off[1]];
                match sc["dtype"].as_str() {
                    Some("F32") => {
                        for (dst, c) in scales.iter_mut().zip(sc_data.chunks_exact(4)) {
                            *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                    }
                    Some("F16") => {
                        for (dst, c) in scales.iter_mut().zip(sc_data.chunks_exact(2)) {
                            *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        }
                    }
                    other => bail!("unsupported row_scales dtype {other:?}"),
                }
            }
            let mut out = Vec::with_capacity(rows * dim);
            for (r_idx, chunk) in data.chunks_exact(dim).enumerate() {
                let s = scales[r_idx];
                for &b in chunk {
                    out.push((b as i8) as f32 * s);
                }
            }
            out
        }
        other => bail!("unsupported dtype {other:?}"),
    };
    if values.len() != shape[0] * shape[1] {
        bail!("tensor {name}: {} values for shape {shape:?}", values.len());
    }
    Ok((values, shape[0], shape[1]))
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if frac == 0 => sign,
        0 => {
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_embedder_is_normalized_and_lexical() {
        let e = HashEmbedder::new(256);
        let a = e.embed("Anna moved to Paris");
        let b = e.embed("anna moved to paris!");
        let c = e.embed("quarterly tax spreadsheet");
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
        assert!((dot(&a, &a) - 1.0).abs() < 1e-4);
        assert!(dot(&a, &b) > 0.99);
        assert!(dot(&a, &c) < 0.5);
        assert_eq!(e.name(), "hash-256");
    }

    #[test]
    fn unigram_viterbi_handles_multilingual_subwords() {
        let spec = serde_json::json!({
            "normalizer": {"type": "Lowercase"},
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [
                    ["<unk>", 0.0],
                    ["\u{2581}hello", -1.5],
                    ["\u{2581}un", -2.0],
                    ["believ", -2.2],
                    ["able", -1.8],
                    ["\u{2581}東京", -2.1],
                    ["駅", -2.5]
                ]
            }
        });
        let ug = Unigram::from_json(&spec).unwrap();
        assert_eq!(ug.tokenize("Hello unbelievable 東京駅 ???", 32, false), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(ug.tokenize("???", 32, true), vec![0, 0, 0, 0]);
    }

    #[test]
    fn pretokenize_splits_punctuation() {
        assert_eq!(bert_pretokenize("hi, there!"), vec!["hi", ",", "there", "!"]);
    }

    #[test]
    fn f16_roundtrip_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0), 0.0);
    }

    #[test]
    fn read_safetensors_q8_roundtrips_i8_and_f32() {
        let dir = tempfile::tempdir().unwrap();
        let dim = 32usize;
        let rows = 4usize;
        let mut f32_vals = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for d in 0..dim {
                f32_vals.push(((r as f32 + 1.0) * 0.37 + (d as f32 - 15.0) * 0.19).sin() * 10.0);
            }
        }
        // Write F32 safetensors
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        let hdr = serde_json::json!({
            "embeddings": {"dtype": "F32", "shape": [rows, dim], "data_offsets": [0, f32_bytes.len()]}
        }).to_string();
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(&f32_bytes);
        let p_f32 = dir.path().join("f32.safetensors");
        std::fs::write(&p_f32, &blob).unwrap();

        let (q8, raw_sc, unit_sc, r0, d0) = read_safetensors_q8(&p_f32, "embeddings").unwrap();
        assert_eq!((r0, d0), (rows, dim));

        // Write native I8 + row_scales safetensors
        let q_bytes: Vec<u8> = q8.iter().map(|&x| x as u8).collect();
        let s_bytes: Vec<u8> = raw_sc.iter().flat_map(|x| x.to_le_bytes()).collect();
        let hdr_i8 = serde_json::json!({
            "embeddings": {"dtype": "I8", "shape": [rows, dim], "data_offsets": [0, q_bytes.len()]},
            "row_scales": {"dtype": "F32", "shape": [rows], "data_offsets": [q_bytes.len(), q_bytes.len() + s_bytes.len()]}
        }).to_string();
        let mut blob_i8 = Vec::new();
        blob_i8.extend_from_slice(&(hdr_i8.len() as u64).to_le_bytes());
        blob_i8.extend_from_slice(hdr_i8.as_bytes());
        blob_i8.extend_from_slice(&q_bytes);
        blob_i8.extend_from_slice(&s_bytes);
        let p_i8 = dir.path().join("i8.safetensors");
        std::fs::write(&p_i8, &blob_i8).unwrap();

        let (q8_2, raw_sc_2, unit_sc_2, r1, d1) = read_safetensors_q8(&p_i8, "embeddings").unwrap();
        assert_eq!((r1, d1), (rows, dim));
        assert_eq!(q8, q8_2);
        assert_eq!(raw_sc, raw_sc_2);
        for r in 0..rows {
            // Reconstructed cosine against original f32 row must exceed 0.999
            let orig = &f32_vals[r * dim..(r + 1) * dim];
            let rec: Vec<f32> = q8_2[r * dim..(r + 1) * dim].iter().map(|&q| q as f32 * raw_sc_2[r]).collect();
            let dot: f32 = orig.iter().zip(&rec).map(|(a, b)| a * b).sum();
            let na = orig.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = rec.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(dot / (na * nb) > 0.999);
            assert!((unit_sc[r] - unit_sc_2[r]).abs() < 1e-3);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dot4_avx2_matches_scalar_reference() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let dim = 256usize;
        let row: Vec<i8> = (0..dim).map(|i| ((i * 37 + 13) % 251) as i32 - 125).map(|x| x as i8).collect();
        let qs: Vec<Vec<i8>> = (0..4)
            .map(|k| (0..dim).map(|i| (((i * (19 + k * 7) + k * 41) % 251) as i32 - 125) as i8).collect())
            .collect();
        let qs16: Vec<Vec<i16>> = qs.iter().map(|q| q.iter().map(|&x| x as i16).collect()).collect();
        let got = unsafe { dot4_i8_i16_avx2(&row, &qs16[0], &qs16[1], &qs16[2], &qs16[3]) };
        for k in 0..4 {
            let expected = dot_i8_16(&row, &qs[k]);
            assert_eq!(got[k], expected, "lane {k}");
            assert_eq!(unsafe { dot1_i8_i16_avx2(&row, &qs16[k]) }, expected);
        }
    }
}
