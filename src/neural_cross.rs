//! Pure-Rust, zero-dependency INT8 BERT/MiniLM Cross-Encoder (`EMBX0003`).
//!
//! Runs any 2-to-6-layer `BertForSequenceClassification` model exported as a single
//! self-contained `EMBX0003` binary (embedded WordPiece vocabulary + per-row symmetric INT8
//! linear/embedding matrices + f32 LayerNorm/biases) directly on CPU with AVX2 dynamic INT8
//! matmul and Rayon parallelism across candidate documents.
//!
//! Typical footprints:
//! - `TinyBERT-L-2` (H=128, L=2, A=2):  `4.78 MB` on disk, ~2–3 ms per 32 candidates
//! - `MiniLM-L-2`   (H=384, L=2, A=12): `16.28 MB` on disk, ~12–18 ms per 32 candidates

#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::embed::bert_pretokenize_each;
use crate::text;

const MAGIC: &[u8; 8] = b"EMBX0003";
const LN_EPS: f32 = 1e-12;
pub const DEFAULT_MAX_SEQ: usize = 192;
pub const DEFAULT_MAX_Q: usize = 48;

/// Compact embedded WordPiece tokenizer (exact BERT `bert-base-uncased` rules + OOV camelCase split).
struct CeTokenizer {
    vocab: HashMap<String, u32>,
    cls_id: u32,
    sep_id: u32,
    unk_id: u32,
}

impl CeTokenizer {
    fn from_vocab_blob(blob: &[u8]) -> Result<Self> {
        let s = std::str::from_utf8(blob).context("EMBX0003 vocab is not valid UTF-8")?;
        let mut vocab = HashMap::with_capacity(32_000);
        for (i, tok) in s.split('\n').enumerate() {
            if !tok.is_empty() {
                vocab.insert(tok.to_string(), i as u32);
            }
        }
        let cls_id = vocab.get("[CLS]").copied().unwrap_or(101);
        let sep_id = vocab.get("[SEP]").copied().unwrap_or(102);
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(100);
        Ok(Self { vocab, cls_id, sep_id, unk_id })
    }

    fn tokenize(&self, t: &str, max: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(max.min(t.len() / 3 + 4));
        let expanded = text::expand_oov_camel(t, |w| self.vocab.contains_key(w));
        let norm = text::normalize(&expanded);
        let mut sub_buf = String::with_capacity(64);
        bert_pretokenize_each(&norm, |word| {
            if ids.len() >= max {
                return;
            }
            if !self.wordpiece_buf(word, &mut ids, &mut sub_buf) {
                ids.push(self.unk_id);
            }
        });
        if ids.len() > max {
            ids.truncate(max);
        }
        ids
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

/// Per-row symmetric INT8 matrix (`rows × cols`): `W[r, c] ~= q[r*cols + c] * scales[r]`.
struct QMat {
    q: Vec<i8>,
    scales: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl QMat {
    #[inline]
    fn row(&self, r: usize) -> (&[i8], f32) {
        let off = r * self.cols;
        (&self.q[off..off + self.cols], self.scales[r])
    }
}

struct BertLayer {
    q_w: QMat,
    q_b: Vec<f32>,
    k_w: QMat,
    k_b: Vec<f32>,
    v_w: QMat,
    v_b: Vec<f32>,
    o_w: QMat,
    o_b: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    ff_up_w: QMat,
    ff_up_b: Vec<f32>,
    ff_dn_w: QMat,
    ff_dn_b: Vec<f32>,
    ff_ln_w: Vec<f32>,
    ff_ln_b: Vec<f32>,
}

pub struct NeuralCross {
    tok: CeTokenizer,
    vocab_size: usize,
    max_pos: usize,
    hidden: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    inter: usize,
    word_emb: QMat,
    pos_emb: Vec<f32>,
    type_emb: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<BertLayer>,
    pooler_w: Option<Vec<f32>>,
    pooler_b: Option<Vec<f32>>,
    cls_w: Vec<f32>,
    cls_b: f32,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.buf.len(), "EMBX0003 truncated at offset {} (need {n})", self.pos);
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>> {
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for chunk in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn qmat(&mut self, rows: usize, cols: usize) -> Result<QMat> {
        let qb = self.take(rows * cols)?;
        let q: Vec<i8> = qb.iter().map(|&x| x as i8).collect();
        let scales = self.f32_vec(rows)?;
        Ok(QMat { q, scales, rows, cols })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut i = 0usize;
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    while i + 64 <= n {
        let a0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let b0 = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let abs_a0 = _mm256_abs_epi8(a0);
        let sgn_b0 = _mm256_sign_epi8(b0, a0);
        let p0 = _mm256_maddubs_epi16(abs_a0, sgn_b0);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));

        let a1 = _mm256_loadu_si256(a.as_ptr().add(i + 32) as *const __m256i);
        let b1 = _mm256_loadu_si256(b.as_ptr().add(i + 32) as *const __m256i);
        let abs_a1 = _mm256_abs_epi8(a1);
        let sgn_b1 = _mm256_sign_epi8(b1, a1);
        let p1 = _mm256_maddubs_epi16(abs_a1, sgn_b1);
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
        i += 64;
    }
    let mut acc = _mm256_add_epi32(acc0, acc1);
    while i + 32 <= n {
        let av = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let bv = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let abs_a = _mm256_abs_epi8(av);
        let sgn_b = _mm256_sign_epi8(bv, av);
        let p = _mm256_maddubs_epi16(abs_a, sgn_b);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
        i += 32;
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    let mut total = _mm_cvtsi128_si32(s32);
    while i < n {
        total += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    total
}

#[cfg(test)]
#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    let mut s = 0i32;
    for (&x, &y) in a.iter().zip(b) {
        s += (x as i32) * (y as i32);
    }
    s
}

/// Dynamically quantize a float vector `x` to symmetric INT8 `[-127, 127]`.
#[inline]
fn quantize_act(x: &[f32], dst: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        dst.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for (d, &v) in dst.iter_mut().zip(x) {
        *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_q8_avx2(x: &[f32], seq_len: usize, w: &QMat, bias: &[f32], out: &mut [f32], xq: &mut [i8]) {
    use std::arch::x86_64::*;
    let in_dim = w.cols;
    let out_dim = w.rows;
    let ones = _mm256_set1_epi16(1);
    let w_q = w.q.as_ptr();
    let w_sc = &w.scales;

    for t in 0..seq_len {
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let x_sc = quantize_act(x_row, &mut xq[..in_dim]);
        let dst = &mut out[t * out_dim..(t + 1) * out_dim];
        if x_sc == 0.0 {
            dst.copy_from_slice(bias);
            continue;
        }
        let xp = xq.as_ptr();
        let mut r = 0usize;
        // 4-way output-row unroll: keeps `xq` hot in registers across 4 rows at once!
        while r + 4 <= out_dim {
            let p0 = w_q.add(r * in_dim);
            let p1 = w_q.add((r + 1) * in_dim);
            let p2 = w_q.add((r + 2) * in_dim);
            let p3 = w_q.add((r + 3) * in_dim);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 32 <= in_dim {
                let xv = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                let abs_x = _mm256_abs_epi8(xv);

                let w0 = _mm256_loadu_si256(p0.add(i) as *const __m256i);
                let m0 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(w0, xv));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(m0, ones));

                let w1 = _mm256_loadu_si256(p1.add(i) as *const __m256i);
                let m1 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(w1, xv));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(m1, ones));

                let w2 = _mm256_loadu_si256(p2.add(i) as *const __m256i);
                let m2 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(w2, xv));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(m2, ones));

                let w3 = _mm256_loadu_si256(p3.add(i) as *const __m256i);
                let m3 = _mm256_maddubs_epi16(abs_x, _mm256_sign_epi8(w3, xv));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(m3, ones));
                i += 32;
            }
            // Horizontal reduce all 4 accumulators cleanly.
            let hsum = |acc: __m256i| -> i32 {
                let hi = _mm256_extracti128_si256(acc, 1);
                let lo = _mm256_castsi256_si128(acc);
                let s128 = _mm_add_epi32(lo, hi);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
                _mm_cvtsi128_si32(s32)
            };
            let mut s0 = hsum(a0);
            let mut s1 = hsum(a1);
            let mut s2 = hsum(a2);
            let mut s3 = hsum(a3);
            while i < in_dim {
                let xi = *xp.add(i) as i32;
                s0 += xi * (*p0.add(i) as i32);
                s1 += xi * (*p1.add(i) as i32);
                s2 += xi * (*p2.add(i) as i32);
                s3 += xi * (*p3.add(i) as i32);
                i += 1;
            }
            dst[r] = bias[r] + (s0 as f32) * (x_sc * w_sc[r]);
            dst[r + 1] = bias[r + 1] + (s1 as f32) * (x_sc * w_sc[r + 1]);
            dst[r + 2] = bias[r + 2] + (s2 as f32) * (x_sc * w_sc[r + 2]);
            dst[r + 3] = bias[r + 3] + (s3 as f32) * (x_sc * w_sc[r + 3]);
            r += 4;
        }
        while r < out_dim {
            let (w_row, sc) = w.row(r);
            let d = dot_i8_avx2(&xq[..in_dim], w_row) as f32;
            dst[r] = bias[r] + d * (x_sc * sc);
            r += 1;
        }
    }
}

/// Compute `out[t, :] = x[t, :] @ W^T + bias` for all `T` tokens using dynamic INT8 matmul.
fn linear_q8(x: &[f32], seq_len: usize, w: &QMat, bias: &[f32], out: &mut [f32], xq: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { linear_q8_avx2(x, seq_len, w, bias, out, xq) };
            return;
        }
    }
    let in_dim = w.cols;
    let out_dim = w.rows;
    for t in 0..seq_len {
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let x_sc = quantize_act(x_row, &mut xq[..in_dim]);
        let dst = &mut out[t * out_dim..(t + 1) * out_dim];
        if x_sc == 0.0 {
            dst.copy_from_slice(bias);
            continue;
        }
        for r in 0..out_dim {
            let (w_row, w_sc) = w.row(r);
            let mut d = 0i32;
            for (&a, &b) in xq[..in_dim].iter().zip(w_row) {
                d += (a as i32) * (b as i32);
            }
            dst[r] = bias[r] + (d as f32) * (x_sc * w_sc);
        }
    }
}

#[derive(Default)]
struct CeScratch {
    x: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    ff: Vec<f32>,
    attn: Vec<f32>,
    xq: Vec<i8>,
    pooled: Vec<f32>,
}

thread_local! {
    static TLS_CE: RefCell<CeScratch> = RefCell::new(CeScratch::default());
}

#[inline]
fn layer_norm_inplace(x: &mut [f32], seq_len: usize, hidden: usize, gamma: &[f32], beta: &[f32]) {
    let inv_h = 1.0 / (hidden as f32);
    for t in 0..seq_len {
        let row = &mut x[t * hidden..(t + 1) * hidden];
        let mut mean = 0.0f32;
        for &v in row.iter() {
            mean += v;
        }
        mean *= inv_h;
        let mut var = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_h + LN_EPS).sqrt();
        for i in 0..hidden {
            row[i] = (row[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

/// Exact Gaussian Error Linear Unit matching PyTorch `F.gelu(x)` (erf-based).
#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-az * az).exp();
    0.5 * x * (1.0 + sign * y)
}

impl NeuralCross {
    /// Load a self-contained `EMBX0003` INT8 BERT cross-encoder binary from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(bytes);
        let magic = c.take(8)?;
        if magic != MAGIC {
            bail!("unsupported neural cross-encoder magic {:?} (expected EMBX0003)", magic);
        }
        let vocab_size = c.u32()? as usize;
        let max_pos = c.u32()? as usize;
        let hidden = c.u32()? as usize;
        let num_layers = c.u32()? as usize;
        let num_heads = c.u32()? as usize;
        let inter = c.u32()? as usize;
        let has_pooler = c.u32()? != 0;
        let vocab_blob_len = c.u32()? as usize;
        ensure!(hidden > 0 && num_heads > 0 && hidden % num_heads == 0, "invalid hidden/heads {hidden}/{num_heads}");
        ensure!(vocab_blob_len > 0, "EMBX0003 missing embedded vocabulary");
        let vocab_blob = c.take(vocab_blob_len)?;
        let tok = CeTokenizer::from_vocab_blob(vocab_blob)?;

        let word_emb = c.qmat(vocab_size, hidden)?;
        let pos_emb = c.f32_vec(max_pos * hidden)?;
        let type_emb = c.f32_vec(2 * hidden)?;
        let emb_ln_w = c.f32_vec(hidden)?;
        let emb_ln_b = c.f32_vec(hidden)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let q_w = c.qmat(hidden, hidden)?;
            let q_b = c.f32_vec(hidden)?;
            let k_w = c.qmat(hidden, hidden)?;
            let k_b = c.f32_vec(hidden)?;
            let v_w = c.qmat(hidden, hidden)?;
            let v_b = c.f32_vec(hidden)?;
            let o_w = c.qmat(hidden, hidden)?;
            let o_b = c.f32_vec(hidden)?;
            let attn_ln_w = c.f32_vec(hidden)?;
            let attn_ln_b = c.f32_vec(hidden)?;
            let ff_up_w = c.qmat(inter, hidden)?;
            let ff_up_b = c.f32_vec(inter)?;
            let ff_dn_w = c.qmat(hidden, inter)?;
            let ff_dn_b = c.f32_vec(hidden)?;
            let ff_ln_w = c.f32_vec(hidden)?;
            let ff_ln_b = c.f32_vec(hidden)?;
            layers.push(BertLayer {
                q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, attn_ln_w, attn_ln_b,
                ff_up_w, ff_up_b, ff_dn_w, ff_dn_b, ff_ln_w, ff_ln_b,
            });
        }

        let (pooler_w, pooler_b) = if has_pooler {
            (Some(c.f32_vec(hidden * hidden)?), Some(c.f32_vec(hidden)?))
        } else {
            (None, None)
        };
        let cls_w = c.f32_vec(hidden)?;
        let cls_b = c.f32_vec(1)?[0];

        Ok(Self {
            tok,
            vocab_size,
            max_pos,
            hidden,
            num_layers,
            num_heads,
            head_dim: hidden / num_heads,
            inter,
            word_emb,
            pos_emb,
            type_emb,
            emb_ln_w,
            emb_ln_b,
            layers,
            pooler_w,
            pooler_b,
            cls_w,
            cls_b,
        })
    }

    pub fn summary(&self) -> String {
        format!("EMBX0003(L={},H={},A={},I={})", self.num_layers, self.hidden, self.num_heads, self.inter)
    }

    /// Pre-tokenize a query once before scoring a shortlist of candidate documents.
    pub fn tokenize_query(&self, query: &str) -> Vec<u32> {
        self.tok.tokenize(query, DEFAULT_MAX_Q)
    }

    /// Score a single `(query, document)` text pair and return the raw relevance logit.
    pub fn score_pair(&self, query: &str, doc: &str) -> f32 {
        let q_ids = self.tokenize_query(query);
        self.score_pretokenized(&q_ids, doc, DEFAULT_MAX_SEQ)
    }

    /// Score a batch of candidate document texts against one query in parallel with Rayon.
    pub fn score_batch(&self, query: &str, docs: &[&str], max_seq: usize) -> Vec<f32> {
        let q_ids = self.tokenize_query(query);
        if docs.len() >= 4 && rayon::current_num_threads() > 1 {
            docs.par_iter()
                .map(|d| self.score_pretokenized(&q_ids, d, max_seq))
                .collect()
        } else {
            docs.iter()
                .map(|d| self.score_pretokenized(&q_ids, d, max_seq))
                .collect()
        }
    }

    pub fn score_pretokenized(&self, q_ids: &[u32], doc: &str, max_seq: usize) -> f32 {
        let cap = max_seq.min(self.max_pos);
        let q_len = q_ids.len().min(cap.saturating_sub(4));
        let d_budget = cap.saturating_sub(q_len + 3);
        let d_ids = self.tok.tokenize(doc, d_budget);

        let seq_len = q_len + d_ids.len() + 3;
        let h = self.hidden;
        let inter = self.inter;

        TLS_CE.with(|cell| {
            let mut sc = cell.borrow_mut();
            let sh = seq_len * h;
            let si = seq_len * inter;
            if sc.x.len() < sh { sc.x.resize(sh, 0.0); }
            if sc.q.len() < sh { sc.q.resize(sh, 0.0); }
            if sc.k.len() < sh { sc.k.resize(sh, 0.0); }
            if sc.v.len() < sh { sc.v.resize(sh, 0.0); }
            if sc.ctx.len() < sh { sc.ctx.resize(sh, 0.0); }
            if sc.proj.len() < sh { sc.proj.resize(sh, 0.0); }
            if sc.ff.len() < si { sc.ff.resize(si, 0.0); }
            if sc.attn.len() < seq_len { sc.attn.resize(seq_len, 0.0); }
            let xq_need = h.max(inter);
            if sc.xq.len() < xq_need { sc.xq.resize(xq_need, 0); }
            if sc.pooled.len() < h { sc.pooled.resize(h, 0.0); }

            let CeScratch { x, q: q_buf, k: k_buf, v: v_buf, ctx: ctx_buf, proj: proj_buf, ff: ff_buf, attn: attn_scores, xq, pooled } = &mut *sc;
            let x = &mut x[..sh];
            let q_buf = &mut q_buf[..sh];
            let k_buf = &mut k_buf[..sh];
            let v_buf = &mut v_buf[..sh];
            let ctx_buf = &mut ctx_buf[..sh];
            let proj_buf = &mut proj_buf[..sh];
            let ff_buf = &mut ff_buf[..si];
            let attn_scores = &mut attn_scores[..seq_len];
            let xq = &mut xq[..xq_need];
            let pooled = &mut pooled[..h];

            // Build embeddings: word_emb + pos_emb + type_emb, then LayerNorm.
            let mut write_tok = |pos: usize, tid: u32, seg: usize| {
                let tid_c = (tid as usize).min(self.vocab_size - 1);
                let (w_row, w_sc) = self.word_emb.row(tid_c);
                let p_row = &self.pos_emb[pos * h..(pos + 1) * h];
                let t_row = &self.type_emb[seg * h..(seg + 1) * h];
                let dst = &mut x[pos * h..(pos + 1) * h];
                for i in 0..h {
                    dst[i] = (w_row[i] as f32) * w_sc + p_row[i] + t_row[i];
                }
            };

            write_tok(0, self.tok.cls_id, 0);
            for (i, &tid) in q_ids[..q_len].iter().enumerate() {
                write_tok(1 + i, tid, 0);
            }
            write_tok(1 + q_len, self.tok.sep_id, 0);
            for (i, &tid) in d_ids.iter().enumerate() {
                write_tok(2 + q_len + i, tid, 1);
            }
            write_tok(2 + q_len + d_ids.len(), self.tok.sep_id, 1);

            layer_norm_inplace(x, seq_len, h, &self.emb_ln_w, &self.emb_ln_b);

            let inv_sqrt_hd = (self.head_dim as f32).sqrt().recip();

            for layer in &self.layers {
                linear_q8(x, seq_len, &layer.q_w, &layer.q_b, q_buf, xq);
                linear_q8(x, seq_len, &layer.k_w, &layer.k_b, k_buf, xq);
                linear_q8(x, seq_len, &layer.v_w, &layer.v_b, v_buf, xq);

                ctx_buf.fill(0.0);
                for head in 0..self.num_heads {
                    let h_off = head * self.head_dim;
                    for i in 0..seq_len {
                        let qi = &q_buf[i * h + h_off..i * h + h_off + self.head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for j in 0..seq_len {
                            let kj = &k_buf[j * h + h_off..j * h + h_off + self.head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..self.head_dim {
                                dot += qi[d] * kj[d];
                            }
                            let s = dot * inv_sqrt_hd;
                            attn_scores[j] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for j in 0..seq_len {
                            let e = (attn_scores[j] - max_s).exp();
                            attn_scores[j] = e;
                            sum_e += e;
                        }
                        let inv_sum = 1.0 / sum_e.max(1e-12);
                        let dst = &mut ctx_buf[i * h + h_off..i * h + h_off + self.head_dim];
                        for j in 0..seq_len {
                            let p = attn_scores[j] * inv_sum;
                            let vj = &v_buf[j * h + h_off..j * h + h_off + self.head_dim];
                            for d in 0..self.head_dim {
                                dst[d] += p * vj[d];
                            }
                        }
                    }
                }

                linear_q8(ctx_buf, seq_len, &layer.o_w, &layer.o_b, proj_buf, xq);
                for i in 0..sh {
                    x[i] += proj_buf[i];
                }
                layer_norm_inplace(x, seq_len, h, &layer.attn_ln_w, &layer.attn_ln_b);

                linear_q8(x, seq_len, &layer.ff_up_w, &layer.ff_up_b, ff_buf, xq);
                for v in ff_buf.iter_mut() {
                    *v = gelu_exact(*v);
                }
                linear_q8(ff_buf, seq_len, &layer.ff_dn_w, &layer.ff_dn_b, proj_buf, xq);
                for i in 0..sh {
                    x[i] += proj_buf[i];
                }
                layer_norm_inplace(x, seq_len, h, &layer.ff_ln_w, &layer.ff_ln_b);
            }

            let cls_raw = &x[0..h];
            if let (Some(pw), Some(pb)) = (&self.pooler_w, &self.pooler_b) {
                for r in 0..h {
                    let row = &pw[r * h..(r + 1) * h];
                    let mut acc = pb[r];
                    for c in 0..h {
                        acc += row[c] * cls_raw[c];
                    }
                    pooled[r] = acc.tanh();
                }
            } else {
                pooled.copy_from_slice(cls_raw);
            }

            let mut logit = self.cls_b;
            for i in 0..h {
                logit += self.cls_w[i] * pooled[i];
            }
            logit
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_i8_matches_scalar_reference() {
        let a: Vec<i8> = (0..197).map(|i| ((i * 37 % 251) as i32 - 125) as i8).collect();
        let b: Vec<i8> = (0..197).map(|i| ((i * 53 % 251) as i32 - 125) as i8).collect();
        let expected: i32 = a.iter().zip(&b).map(|(&x, &y)| (x as i32) * (y as i32)).sum();
        assert_eq!(dot_i8(&a, &b), expected);
    }

    #[test]
    fn gelu_exact_matches_reference_points() {
        assert!(gelu_exact(0.0).abs() < 1e-6);
        assert!((gelu_exact(1.0) - 0.8413447).abs() < 1e-4);
        assert!((gelu_exact(-1.0) - (-0.15865525)).abs() < 1e-4);
    }
}
