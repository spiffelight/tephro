use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::text;

/// Turns text into an L2-normalized vector. Implementations must be cheap enough to call
/// on every turn: no neural network runs at query time.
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
        let model = &tok["model"];
        if model["type"] != "WordPiece" {
            bail!("unsupported tokenizer type {:?}; only WordPiece is implemented", model["type"]);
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
        let mut ids = Vec::new();
        for word in bert_pretokenize(&text::normalize(t)) {
            if !self.wordpiece(&word, &mut ids) && keep_unk {
                ids.extend(self.unk);
            }
            if ids.len() >= max {
                ids.truncate(max);
                break;
            }
        }
        ids
    }

    fn wordpiece(&self, word: &str, out: &mut Vec<u32>) -> bool {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > 100 {
            return false;
        }
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let mut s: String = chars[start..end].iter().collect();
                if start > 0 {
                    s.insert_str(0, "##");
                }
                if let Some(&id) = self.vocab.get(&s) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    pieces.push(id);
                    start = end;
                }
                None => return false,
            }
        }
        out.extend(pieces);
        true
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
}

/// Model2Vec static embeddings (e.g. potion-base-8M): WordPiece tokens, then the mean of
/// their rows, then L2 normalization. Matches `StaticModel.encode` with unknown tokens
/// dropped and no special tokens.
pub struct StaticEmbedder {
    wp: WordPiece,
    emb: Vec<f32>,
    dim: usize,
    max_tokens: usize,
}

impl StaticEmbedder {
    pub fn load(dir: &Path) -> Result<Self> {
        let wp = WordPiece::load(&dir.join("tokenizer.json"))?;
        let (emb, rows, dim) = read_safetensors_f32(&dir.join("model.safetensors"), "embeddings")?;
        if wp.max_id() as usize >= rows {
            bail!("vocab id {} exceeds embedding rows {rows}", wp.max_id());
        }
        Ok(Self { wp, emb, dim, max_tokens: 512 })
    }

    pub fn tokenize(&self, t: &str) -> Vec<u32> {
        self.wp.tokenize(t, self.max_tokens, false)
    }
}

impl Embedder for StaticEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, t: &str) -> Vec<f32> {
        let mut v = vec![0.0; self.dim];
        for id in self.tokenize(t) {
            let row = &self.emb[id as usize * self.dim..(id as usize + 1) * self.dim];
            v.iter_mut().zip(row).for_each(|(a, b)| *a += b);
        }
        l2_normalize(&mut v);
        v
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// BERT pre-tokenization: split on whitespace, and make every punctuation and CJK
/// character its own token.
pub(crate) fn bert_pretokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if c.is_control() {
            continue;
        } else if is_cjk(c) || (!c.is_alphanumeric() && c != '\u{200d}') {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(c.to_string());
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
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
            // Subnormal: renormalize.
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
}
