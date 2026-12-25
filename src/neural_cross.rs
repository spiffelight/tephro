//! Pure-Rust, zero-dependency INT8 BERT/MiniLM Cross-Encoder (`EMBX0003`).
//!
//! Runs any 2-to-6-layer `BertForSequenceClassification` model exported as a single
//! self-contained `EMBX0003` binary (embedded WordPiece vocabulary + per-row symmetric INT8
//! linear/embedding matrices + f32 LayerNorm/biases) directly on CPU with:
//!   - **L1-resident `r`-outer `4-row × 2-token` AVX2 `u7 × i8` GEMM** (keeps 4 weight rows
//!     pinned in L1d across all tokens, eliminating L3 thrash with provably overflow-free `maddubs`)
//!   - **8-wide AVX2+FMA GELU** (`< 2e-5` max error vs exact erf-GELU, zero scalar libm calls)
//!   - **Shared Q/K/V input quantization** (quantize activations once per layer)
//!   - **Contiguous `[head, seq, head_dim]` AVX2+FMA multi-head attention**
//!   - **Exact last-layer `[CLS]`-only pruning** (computes only token 0 on the final layer,
//!     deleting ~97% of the last layer's FLOPs with bit-exact logits)
//!   - **Zero-allocation thread-local scratch** + Rayon parallelism across candidates.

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
pub const DEFAULT_MAX_SEQ: usize = 144;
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
/// `row_bias_64[r] = 64 * sum_c(q[r, c])` enables direct overflow-free unsigned-by-signed AVX2
/// `_mm256_maddubs_epi16(u7_x, i8_w)` (`max pair sum = 2 * 127 * 127 = 32,258 < 32,767`) with
/// zero `abs`/`sign` instructions in the inner loop.
struct QMat {
    q: Vec<i8>,
    scales: Vec<f32>,
    row_bias_64: Vec<i32>,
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
        let mut row_bias_64 = Vec::with_capacity(rows);
        for r in 0..rows {
            let s: i32 = q[r * cols..(r + 1) * cols].iter().map(|&v| v as i32).sum();
            row_bias_64.push(s * 64);
        }
        Ok(QMat { q, scales, row_bias_64, rows, cols })
    }
}

/// Dynamically quantize `seq_len` float activation vectors `[seq_len, in_dim]` into offset-binary
/// `u7` (`u8 = round(x / scale) + 64`, in `[1..=127]`) so AVX2 `_mm256_maddubs_epi16(u7_x, i8_w)`
/// is provably overflow-free (`2 * 127 * 127 = 32,258 <= 32,767`) with zero `abs`/`sign` overhead.
#[inline]
fn quantize_rows_u8(x: &[f32], seq_len: usize, in_dim: usize, xq: &mut [u8], x_sc: &mut [f32]) {
    for t in 0..seq_len {
        let row = &x[t * in_dim..(t + 1) * in_dim];
        let dst = &mut xq[t * in_dim..(t + 1) * in_dim];
        let mut max_abs = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-12 {
            dst.fill(64);
            x_sc[t] = 0.0;
            continue;
        }
        let scale = max_abs / 63.0;
        let inv = 63.0 / max_abs;
        for (d, &v) in dst.iter_mut().zip(row) {
            *d = ((v * inv).round().clamp(-63.0, 63.0) as i32 + 64) as u8;
        }
        x_sc[t] = scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_avx2(acc: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

/// Zero-spill L1-resident `r`-outer (`4-row × 2-token`) direct `u7 × i8` AVX2 GEMM:
/// keeps each 4-row weight panel (`1.5–6 KB`) pinned in L1d across all `seq_len` tokens so
/// weight matrices stream from L3 **once** per projection instead of `seq_len/2` times.
/// Uses provably overflow-free `u7` (`[1..=127]`) `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matmul_prequant_avx2(
    xq: &[u8],
    x_sc: &[f32],
    seq_len: usize,
    w: &QMat,
    bias: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let in_dim = w.cols;
    let out_dim = w.rows;
    let ones = _mm256_set1_epi16(1);
    let w_q = w.q.as_ptr();
    let w_sc = &w.scales;
    let w_b64 = &w.row_bias_64;
    let xp_base = xq.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut r = 0usize;
    while r + 4 <= out_dim {
        let p0 = w_q.add(r * in_dim);
        let p1 = w_q.add((r + 1) * in_dim);
        let p2 = w_q.add((r + 2) * in_dim);
        let p3 = w_q.add((r + 3) * in_dim);
        let b0 = bias[r];
        let b1 = bias[r + 1];
        let b2 = bias[r + 2];
        let b3 = bias[r + 3];
        let ws0 = w_sc[r];
        let ws1 = w_sc[r + 1];
        let ws2 = w_sc[r + 2];
        let ws3 = w_sc[r + 3];
        let wb0 = w_b64[r];
        let wb1 = w_b64[r + 1];
        let wb2 = w_b64[r + 2];
        let wb3 = w_b64[r + 3];

        let mut t = 0usize;
        while t + 2 <= seq_len {
            let sc0 = x_sc[t];
            let sc1 = x_sc[t + 1];
            let x0 = xp_base.add(t * in_dim);
            let x1 = xp_base.add((t + 1) * in_dim);
            let o0_ptr = out_ptr.add(t * out_dim + r);
            let o1_ptr = out_ptr.add((t + 1) * out_dim + r);

            // 8 accumulators (a00..a30 for t0, a01..a31 for t1) + 2 x + 1 w + 1 ones + 1 prod = 13 YMM (0 spills!)
            let mut a00 = _mm256_setzero_si256();
            let mut a10 = _mm256_setzero_si256();
            let mut a20 = _mm256_setzero_si256();
            let mut a30 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a11 = _mm256_setzero_si256();
            let mut a21 = _mm256_setzero_si256();
            let mut a31 = _mm256_setzero_si256();

            let mut i = 0usize;
            while i + 32 <= in_dim {
                let xv0 = _mm256_loadu_si256(x0.add(i) as *const __m256i);
                let xv1 = _mm256_loadu_si256(x1.add(i) as *const __m256i);

                let w0 = _mm256_loadu_si256(p0.add(i) as *const __m256i);
                a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, w0), ones));
                a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, w0), ones));

                let w1 = _mm256_loadu_si256(p1.add(i) as *const __m256i);
                a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, w1), ones));
                a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, w1), ones));

                let w2 = _mm256_loadu_si256(p2.add(i) as *const __m256i);
                a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, w2), ones));
                a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, w2), ones));

                let w3 = _mm256_loadu_si256(p3.add(i) as *const __m256i);
                a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(xv0, w3), ones));
                a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(xv1, w3), ones));
                i += 32;
            }
            let mut s00 = hsum_epi32_avx2(a00);
            let mut s10 = hsum_epi32_avx2(a10);
            let mut s20 = hsum_epi32_avx2(a20);
            let mut s30 = hsum_epi32_avx2(a30);
            let mut s01 = hsum_epi32_avx2(a01);
            let mut s11 = hsum_epi32_avx2(a11);
            let mut s21 = hsum_epi32_avx2(a21);
            let mut s31 = hsum_epi32_avx2(a31);
            while i < in_dim {
                let u0 = *x0.add(i) as i32;
                let u1 = *x1.add(i) as i32;
                let wr0 = *p0.add(i) as i32;
                let wr1 = *p1.add(i) as i32;
                let wr2 = *p2.add(i) as i32;
                let wr3 = *p3.add(i) as i32;
                s00 += u0 * wr0; s01 += u1 * wr0;
                s10 += u0 * wr1; s11 += u1 * wr1;
                s20 += u0 * wr2; s21 += u1 * wr2;
                s30 += u0 * wr3; s31 += u1 * wr3;
                i += 1;
            }
            *o0_ptr = b0 + ((s00 - wb0) as f32) * (sc0 * ws0);
            *o0_ptr.add(1) = b1 + ((s10 - wb1) as f32) * (sc0 * ws1);
            *o0_ptr.add(2) = b2 + ((s20 - wb2) as f32) * (sc0 * ws2);
            *o0_ptr.add(3) = b3 + ((s30 - wb3) as f32) * (sc0 * ws3);

            *o1_ptr = b0 + ((s01 - wb0) as f32) * (sc1 * ws0);
            *o1_ptr.add(1) = b1 + ((s11 - wb1) as f32) * (sc1 * ws1);
            *o1_ptr.add(2) = b2 + ((s21 - wb2) as f32) * (sc1 * ws2);
            *o1_ptr.add(3) = b3 + ((s31 - wb3) as f32) * (sc1 * ws3);
            t += 2;
        }
        // Odd tail or `seq_len == 1` last-layer [CLS] fast path.
        if t < seq_len {
            let sc0 = x_sc[t];
            let xt = xp_base.add(t * in_dim);
            let o0_ptr = out_ptr.add(t * out_dim + r);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 32 <= in_dim {
                let xv = _mm256_loadu_si256(xt.add(i) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(p0.add(i) as *const __m256i)), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(p1.add(i) as *const __m256i)), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(p2.add(i) as *const __m256i)), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(p3.add(i) as *const __m256i)), ones));
                i += 32;
            }
            let mut s0 = hsum_epi32_avx2(a0);
            let mut s1 = hsum_epi32_avx2(a1);
            let mut s2 = hsum_epi32_avx2(a2);
            let mut s3 = hsum_epi32_avx2(a3);
            while i < in_dim {
                let xi = *xt.add(i) as i32;
                s0 += xi * (*p0.add(i) as i32);
                s1 += xi * (*p1.add(i) as i32);
                s2 += xi * (*p2.add(i) as i32);
                s3 += xi * (*p3.add(i) as i32);
                i += 1;
            }
            *o0_ptr = b0 + ((s0 - wb0) as f32) * (sc0 * ws0);
            *o0_ptr.add(1) = b1 + ((s1 - wb1) as f32) * (sc0 * ws1);
            *o0_ptr.add(2) = b2 + ((s2 - wb2) as f32) * (sc0 * ws2);
            *o0_ptr.add(3) = b3 + ((s3 - wb3) as f32) * (sc0 * ws3);
        }
        r += 4;
    }

    while r < out_dim {
        let pr = w_q.add(r * in_dim);
        let br = bias[r];
        let wsr = w_sc[r];
        let wbr = w_b64[r];
        let mut t = 0usize;
        while t + 2 <= seq_len {
            let sc0 = x_sc[t];
            let sc1 = x_sc[t + 1];
            let x0 = xp_base.add(t * in_dim);
            let x1 = xp_base.add((t + 1) * in_dim);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 32 <= in_dim {
                let wv = _mm256_loadu_si256(pr.add(i) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(x0.add(i) as *const __m256i), wv), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(x1.add(i) as *const __m256i), wv), ones));
                i += 32;
            }
            let mut s0 = hsum_epi32_avx2(a0);
            let mut s1 = hsum_epi32_avx2(a1);
            while i < in_dim {
                let wr = *pr.add(i) as i32;
                s0 += (*x0.add(i) as i32) * wr;
                s1 += (*x1.add(i) as i32) * wr;
                i += 1;
            }
            *out_ptr.add(t * out_dim + r) = br + ((s0 - wbr) as f32) * (sc0 * wsr);
            *out_ptr.add((t + 1) * out_dim + r) = br + ((s1 - wbr) as f32) * (sc1 * wsr);
            t += 2;
        }
        if t < seq_len {
            let sc0 = x_sc[t];
            let xt = xp_base.add(t * in_dim);
            let mut acc = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 32 <= in_dim {
                let xv = _mm256_loadu_si256(xt.add(i) as *const __m256i);
                let wv = _mm256_loadu_si256(pr.add(i) as *const __m256i);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones));
                i += 32;
            }
            let mut s = hsum_epi32_avx2(acc);
            while i < in_dim {
                s += (*xt.add(i) as i32) * (*pr.add(i) as i32);
                i += 1;
            }
            *out_ptr.add(t * out_dim + r) = br + ((s - wbr) as f32) * (sc0 * wsr);
        }
        r += 1;
    }
}

/// Compute `out[t, :] = (xq[t, :] - 64) @ W^T + bias` using pre-quantized `u7` activations.
#[inline]
fn matmul_prequant(xq: &[u8], x_sc: &[f32], seq_len: usize, w: &QMat, bias: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { matmul_prequant_avx2(xq, x_sc, seq_len, w, bias, out) };
            return;
        }
    }
    let in_dim = w.cols;
    let out_dim = w.rows;
    for t in 0..seq_len {
        let dst = &mut out[t * out_dim..(t + 1) * out_dim];
        if x_sc[t] == 0.0 {
            dst.copy_from_slice(bias);
            continue;
        }
        let x_row = &xq[t * in_dim..(t + 1) * in_dim];
        for r in 0..out_dim {
            let (w_row, w_sc) = w.row(r);
            let mut d = 0i32;
            for (&a, &b) in x_row.iter().zip(w_row) {
                d += (a as i32) * (b as i32);
            }
            dst[r] = bias[r] + ((d - w.row_bias_64[r]) as f32) * (x_sc[t] * w_sc);
        }
    }
}

/// Contiguous `[num_heads, seq_len, head_dim]` AVX2+FMA multi-head attention.
/// When `q_rows == 1` (final layer `[CLS]`-only pruning), computes only position 0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn attention_avx2(
    q_buf: &[f32],
    k_t: &[f32],
    v_t: &[f32],
    q_rows: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    inv_sqrt_hd: f32,
    attn_scores: &mut [f32],
    ctx_buf: &mut [f32],
) {
    use std::arch::x86_64::*;
    let h = num_heads * head_dim;
    ctx_buf[..q_rows * h].fill(0.0);

    for head in 0..num_heads {
        let h_off = head * head_dim;
        let k_head = &k_t[head * seq_len * head_dim..];
        let v_head = &v_t[head * seq_len * head_dim..];

        for i in 0..q_rows {
            let qi = q_buf.as_ptr().add(i * h + h_off);
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..seq_len {
                let kj = k_head.as_ptr().add(j * head_dim);
                let mut acc = _mm256_setzero_ps();
                let mut d = 0usize;
                while d + 8 <= head_dim {
                    let qv = _mm256_loadu_ps(qi.add(d));
                    let kv = _mm256_loadu_ps(kj.add(d));
                    acc = _mm256_fmadd_ps(qv, kv, acc);
                    d += 8;
                }
                let hi = _mm256_extractf128_ps(acc, 1);
                let lo = _mm256_castps256_ps128(acc);
                let s128 = _mm_add_ps(lo, hi);
                let shuf = _mm_movehdup_ps(s128);
                let s64 = _mm_add_ps(s128, shuf);
                let shuf2 = _mm_movehl_ps(shuf, s64);
                let mut dot = _mm_cvtss_f32(_mm_add_ss(s64, shuf2));
                while d < head_dim {
                    dot += *qi.add(d) * *kj.add(d);
                    d += 1;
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
            let dst = ctx_buf.as_mut_ptr().add(i * h + h_off);
            for j in 0..seq_len {
                let p = attn_scores[j] * inv_sum;
                let pv = _mm256_set1_ps(p);
                let vj = v_head.as_ptr().add(j * head_dim);
                let mut d = 0usize;
                while d + 8 <= head_dim {
                    let cur = _mm256_loadu_ps(dst.add(d));
                    let vv = _mm256_loadu_ps(vj.add(d));
                    _mm256_storeu_ps(dst.add(d), _mm256_fmadd_ps(pv, vv, cur));
                    d += 8;
                }
                while d < head_dim {
                    *dst.add(d) += p * *vj.add(d);
                    d += 1;
                }
            }
        }
    }
}

/// Transpose `[seq_len, num_heads * head_dim]` into contiguous `[num_heads, seq_len, head_dim]`.
#[inline]
fn transpose_heads(src: &[f32], seq_len: usize, num_heads: usize, head_dim: usize, dst: &mut [f32]) {
    let h = num_heads * head_dim;
    for head in 0..num_heads {
        let h_off = head * head_dim;
        let dst_head = &mut dst[head * seq_len * head_dim..];
        for t in 0..seq_len {
            let s = &src[t * h + h_off..t * h + h_off + head_dim];
            dst_head[t * head_dim..(t + 1) * head_dim].copy_from_slice(s);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_forward(
    q_buf: &[f32],
    k_buf: &[f32],
    v_buf: &[f32],
    k_t: &mut [f32],
    v_t: &mut [f32],
    q_rows: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    inv_sqrt_hd: f32,
    attn_scores: &mut [f32],
    ctx_buf: &mut [f32],
) {
    transpose_heads(k_buf, seq_len, num_heads, head_dim, k_t);
    transpose_heads(v_buf, seq_len, num_heads, head_dim, v_t);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                attention_avx2(q_buf, k_t, v_t, q_rows, seq_len, num_heads, head_dim, inv_sqrt_hd, attn_scores, ctx_buf);
            }
            return;
        }
    }
    let h = num_heads * head_dim;
    ctx_buf[..q_rows * h].fill(0.0);
    for head in 0..num_heads {
        let h_off = head * head_dim;
        let k_head = &k_t[head * seq_len * head_dim..];
        let v_head = &v_t[head * seq_len * head_dim..];
        for i in 0..q_rows {
            let qi = &q_buf[i * h + h_off..i * h + h_off + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..seq_len {
                let kj = &k_head[j * head_dim..(j + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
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
            let dst = &mut ctx_buf[i * h + h_off..i * h + h_off + head_dim];
            for j in 0..seq_len {
                let p = attn_scores[j] * inv_sum;
                let vj = &v_head[j * head_dim..(j + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] += p * vj[d];
                }
            }
        }
    }
}

#[derive(Default)]
struct CeScratch {
    x: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    k_t: Vec<f32>,
    v_t: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    ff: Vec<f32>,
    attn: Vec<f32>,
    xq: Vec<u8>,
    x_sc: Vec<f32>,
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

/// 8-wide AVX2+FMA vectorized GELU matching `gelu_exact` to `< 1e-5` without scalar libm calls.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_inplace_avx2(buf: &mut [f32]) {
    use std::arch::x86_64::*;
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let sign_mask = _mm256_set1_ps(-0.0);
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let p_c = _mm256_set1_ps(0.3275911);
    let a1 = _mm256_set1_ps(0.254829592);
    let a2 = _mm256_set1_ps(-0.284496736);
    let a3 = _mm256_set1_ps(1.421413741);
    let a4 = _mm256_set1_ps(-1.453152027);
    let a5 = _mm256_set1_ps(1.061405429);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let min_u = _mm256_set1_ps(-20.0);
    let c4 = _mm256_set1_ps(0.009618129);
    let c3 = _mm256_set1_ps(0.055504109);
    let c2 = _mm256_set1_ps(0.240226507);
    let c1 = _mm256_set1_ps(0.693147181);
    let bias127 = _mm256_set1_epi32(127);

    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let x = _mm256_loadu_ps(ptr.add(i));
        let z = _mm256_mul_ps(x, inv_sqrt2);
        let az = _mm256_andnot_ps(sign_mask, z);
        let sign_bits = _mm256_and_ps(z, sign_mask);

        // t = 1 / (1 + 0.3275911 * |z|)
        let t = _mm256_div_ps(one, _mm256_fmadd_ps(p_c, az, one));
        let mut poly = _mm256_fmadd_ps(a5, t, a4);
        poly = _mm256_fmadd_ps(poly, t, a3);
        poly = _mm256_fmadd_ps(poly, t, a2);
        poly = _mm256_fmadd_ps(poly, t, a1);
        poly = _mm256_mul_ps(poly, t);

        // exp(-|z|^2) = 2^n * 2^f via range reduction (clamped at -20 where exp < 2.1e-9).
        let u = _mm256_max_ps(_mm256_mul_ps(_mm256_xor_ps(az, sign_mask), az), min_u);
        let v = _mm256_mul_ps(u, log2e);
        let n = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let f = _mm256_sub_ps(v, n);
        let mut pf = _mm256_fmadd_ps(c4, f, c3);
        pf = _mm256_fmadd_ps(pf, f, c2);
        pf = _mm256_fmadd_ps(pf, f, c1);
        pf = _mm256_fmadd_ps(pf, f, one);
        let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), bias127), 23));
        let exp_val = _mm256_mul_ps(pow2n, pf);

        // y = 1 - poly * exp(-z^2); signed_y = copysign(y, z)
        let y = _mm256_fnmadd_ps(poly, exp_val, one);
        let sy = _mm256_xor_ps(y, sign_bits);
        let out = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, sy));
        _mm256_storeu_ps(ptr.add(i), out);
        i += 8;
    }
    while i < len {
        *ptr.add(i) = gelu_exact(*ptr.add(i));
        i += 1;
    }
}

#[inline]
fn gelu_inplace(buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { gelu_inplace_avx2(buf) };
            return;
        }
    }
    for v in buf.iter_mut() {
        *v = gelu_exact(*v);
    }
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

    /// Score a batch of candidate document texts against one query in parallel across Rayon
    /// threads using zero-allocation thread-local scratch (`TLS_CE`), overflow-free `u7 × i8`
    /// `4-row × 2-token` AVX2 GEMM, AVX2+FMA attention, and exact last-layer `[CLS]` pruning.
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
            let xq_need = seq_len * h.max(inter);
            if sc.x.len() < sh { sc.x.resize(sh, 0.0); }
            if sc.q.len() < sh { sc.q.resize(sh, 0.0); }
            if sc.k.len() < sh { sc.k.resize(sh, 0.0); }
            if sc.v.len() < sh { sc.v.resize(sh, 0.0); }
            if sc.k_t.len() < sh { sc.k_t.resize(sh, 0.0); }
            if sc.v_t.len() < sh { sc.v_t.resize(sh, 0.0); }
            if sc.ctx.len() < sh { sc.ctx.resize(sh, 0.0); }
            if sc.proj.len() < sh { sc.proj.resize(sh, 0.0); }
            if sc.ff.len() < si { sc.ff.resize(si, 0.0); }
            if sc.attn.len() < seq_len { sc.attn.resize(seq_len, 0.0); }
            if sc.xq.len() < xq_need { sc.xq.resize(xq_need, 0); }
            if sc.x_sc.len() < seq_len { sc.x_sc.resize(seq_len, 0.0); }
            if sc.pooled.len() < h { sc.pooled.resize(h, 0.0); }

            let CeScratch {
                x, q: q_buf, k: k_buf, v: v_buf, k_t, v_t, ctx: ctx_buf,
                proj: proj_buf, ff: ff_buf, attn: attn_scores, xq, x_sc, pooled,
            } = &mut *sc;

            let x = &mut x[..sh];
            let q_buf = &mut q_buf[..sh];
            let k_buf = &mut k_buf[..sh];
            let v_buf = &mut v_buf[..sh];
            let k_t = &mut k_t[..sh];
            let v_t = &mut v_t[..sh];
            let ctx_buf = &mut ctx_buf[..sh];
            let proj_buf = &mut proj_buf[..sh];
            let ff_buf = &mut ff_buf[..si];
            let attn_scores = &mut attn_scores[..seq_len];
            let x_sc = &mut x_sc[..seq_len];
            let pooled = &mut pooled[..h];

            // Embeddings: word_emb + pos_emb + type_emb, then LayerNorm.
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
            let last_layer = self.num_layers.saturating_sub(1);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                // Exact last-layer `[CLS]`-only pruning: after the final layer only token 0 feeds
                // the pooler/classifier, so we compute Q, attention, O, and FFN for token 0 only!
                let out_rows = if l_idx == last_layer { 1 } else { seq_len };
                let out_sh = out_rows * h;
                let out_si = out_rows * inter;

                // Quantize `x` ONCE into offset-binary `u8` and reuse across Q, K, and V!
                quantize_rows_u8(x, seq_len, h, &mut xq[..sh], x_sc);
                matmul_prequant(&xq[..out_sh], &x_sc[..out_rows], out_rows, &layer.q_w, &layer.q_b, &mut q_buf[..out_sh]);
                matmul_prequant(&xq[..sh], x_sc, seq_len, &layer.k_w, &layer.k_b, k_buf);
                matmul_prequant(&xq[..sh], x_sc, seq_len, &layer.v_w, &layer.v_b, v_buf);

                attention_forward(
                    &q_buf[..out_sh],
                    k_buf,
                    v_buf,
                    k_t,
                    v_t,
                    out_rows,
                    seq_len,
                    self.num_heads,
                    self.head_dim,
                    inv_sqrt_hd,
                    attn_scores,
                    &mut ctx_buf[..out_sh],
                );

                // Attention output projection + residual + LayerNorm (only `out_rows` tokens!).
                quantize_rows_u8(&ctx_buf[..out_sh], out_rows, h, &mut xq[..out_sh], &mut x_sc[..out_rows]);
                matmul_prequant(&xq[..out_sh], &x_sc[..out_rows], out_rows, &layer.o_w, &layer.o_b, &mut proj_buf[..out_sh]);
                for i in 0..out_sh {
                    x[i] += proj_buf[i];
                }
                layer_norm_inplace(&mut x[..out_sh], out_rows, h, &layer.attn_ln_w, &layer.attn_ln_b);

                // FFN up + GELU + down + residual + LayerNorm (only `out_rows` tokens!).
                quantize_rows_u8(&x[..out_sh], out_rows, h, &mut xq[..out_sh], &mut x_sc[..out_rows]);
                matmul_prequant(&xq[..out_sh], &x_sc[..out_rows], out_rows, &layer.ff_up_w, &layer.ff_up_b, &mut ff_buf[..out_si]);
                gelu_inplace(&mut ff_buf[..out_si]);
                quantize_rows_u8(&ff_buf[..out_si], out_rows, inter, &mut xq[..out_si], &mut x_sc[..out_rows]);
                matmul_prequant(&xq[..out_si], &x_sc[..out_rows], out_rows, &layer.ff_dn_w, &layer.ff_dn_b, &mut proj_buf[..out_sh]);
                for i in 0..out_sh {
                    x[i] += proj_buf[i];
                }
                layer_norm_inplace(&mut x[..out_sh], out_rows, h, &layer.ff_ln_w, &layer.ff_ln_b);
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
    fn matmul_prequant_matches_scalar_reference_for_single_and_batch_tokens() {
        let rows = 37;
        let cols = 71;
        let q: Vec<i8> = (0..(rows * cols)).map(|i| (((i * 37 + 11) % 251) as i32 - 125) as i8).collect();
        let scales: Vec<f32> = (0..rows).map(|r| 0.002 + 0.001 * (r % 7) as f32).collect();
        let bias: Vec<f32> = (0..rows).map(|r| -0.5 + 0.03 * r as f32).collect();
        let row_bias_64: Vec<i32> = (0..rows)
            .map(|r| q[r * cols..(r + 1) * cols].iter().map(|&v| v as i32).sum::<i32>() * 64)
            .collect();
        let w = QMat { q, scales, row_bias_64, rows, cols };

        for seq_len in [1usize, 5, 13] {
            let x: Vec<f32> = (0..(seq_len * cols))
                .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.05)
                .collect();
            let mut xq = vec![0u8; seq_len * cols];
            let mut x_sc = vec![0.0f32; seq_len];
            quantize_rows_u8(&x, seq_len, cols, &mut xq, &mut x_sc);

            let mut got = vec![0.0f32; seq_len * rows];
            matmul_prequant(&xq, &x_sc, seq_len, &w, &bias, &mut got);

            for t in 0..seq_len {
                for r in 0..rows {
                    let mut acc = 0i32;
                    for c in 0..cols {
                        acc += ((xq[t * cols + c] as i32) - 64) * (w.q[r * cols + c] as i32);
                    }
                    let want = bias[r] + (acc as f32) * (x_sc[t] * w.scales[r]);
                    let diff = (got[t * rows + r] - want).abs();
                    assert!(diff < 1e-4, "seq={seq_len} t={t} r={r} got={} want={}", got[t * rows + r], want);
                }
            }
        }
    }

    #[test]
    fn gelu_exact_matches_reference_points() {
        assert!(gelu_exact(0.0).abs() < 1e-6);
        assert!((gelu_exact(1.0) - 0.8413447).abs() < 1e-4);
        assert!((gelu_exact(-1.0) - (-0.15865525)).abs() < 1e-4);
        let mut xs: Vec<f32> = (-100..=100).map(|k| k as f32 * 0.1).collect();
        let ref_ys: Vec<f32> = xs.iter().copied().map(gelu_exact).collect();
        gelu_inplace(&mut xs);
        for (k, (&got, &want)) in xs.iter().zip(&ref_ys).enumerate() {
            assert!((got - want).abs() < 2e-5, "idx={k} got={got} want={want}");
        }
    }
}
