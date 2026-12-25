#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::embed::{read_safetensors_q8, QuantizedVocab};

pub const D_IN: usize = 256;
pub const D_HID: usize = 64;
pub const MAX_Q: usize = 32;
pub const MAX_D: usize = 128;
const SPAN_W: usize = 12;
const MAX_FEATS: usize = 18;
const MAX_MLP_HID: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossVersion {
    V1,
    V2,
}

pub struct QueryState {
    pub q_ids: Vec<u32>,
    pub q_raw_u: Vec<[f32; D_IN]>,
    pub q_raw_q16: Vec<[i16; D_IN]>,
    pub q_raw_sc: Vec<f32>,
    pub q_pool_u: [f32; D_IN],
    pub uq: Vec<[f32; D_HID]>,
    pub cq_pool_u: [f32; D_HID],
    pub qw: Vec<f32>,
}

/// Reusable thread-local scratchpad: zero heap allocations per candidate in hot rerank!
struct CrossScratch {
    x: [[f32; D_HID]; MAX_D],
    normed: [[f32; D_HID]; MAX_D],
    dw: [[f32; D_HID]; MAX_D],
    ud: [[f32; D_HID]; MAX_D],
    sim: [f32; MAX_Q * MAX_D],
    max_vals: [f32; MAX_Q],
    raw_max: [f32; MAX_Q],
    argmax_j: [usize; MAX_Q],
}

impl Default for CrossScratch {
    fn default() -> Self {
        Self {
            x: [[0.0; D_HID]; MAX_D],
            normed: [[0.0; D_HID]; MAX_D],
            dw: [[0.0; D_HID]; MAX_D],
            ud: [[0.0; D_HID]; MAX_D],
            sim: [0.0; MAX_Q * MAX_D],
            max_vals: [0.0; MAX_Q],
            raw_max: [0.0; MAX_Q],
            argmax_j: [0; MAX_Q],
        }
    }
}

thread_local! {
    static CROSS_SCRATCH: RefCell<CrossScratch> = RefCell::new(CrossScratch::default());
}

pub struct EmberCross {
    version: CrossVersion,
    n_feats: usize,
    mlp_hid: usize,
    /// Shared INT8 quantized vocab table (zero RAM duplication when shared with StaticEmbedder!).
    qvocab: Arc<QuantizedVocab>,
    /// Pre-projected INT8 table (vocab * 64 = 1.89 MiB, L2-cache friendly).
    proj_q8: Vec<i8>,
    proj_sc: Vec<f32>,
    pub vocab: usize,
    ln1_w: [f32; D_HID],
    ln1_b: [f32; D_HID],
    /// Pre-transposed depthwise conv weights: [kernel_pos][channel] for contiguous 64-wide AVX2 FMA.
    dw1_wt: [[f32; D_HID]; 3],
    dw1_b: [f32; D_HID],
    /// Pre-transposed pointwise conv weights: [in_channel][out_channel] for zero-horizontal-reduce AVX2 FMA.
    pw1_wt: [[f32; D_HID]; D_HID],
    pw1_b: [f32; D_HID],
    ln2_w: [f32; D_HID],
    ln2_b: [f32; D_HID],
    dw2_wt: [[f32; D_HID]; 5],
    dw2_b: [f32; D_HID],
    pw2_wt: [[f32; D_HID]; D_HID],
    pw2_b: [f32; D_HID],
    res_scale: [f32; 2],
    q_gate_w: [f32; D_HID],
    q_gate_b: f32,
    idf_scale: f32,
    mlp1_w: Vec<f32>, // (mlp_hid, n_feats)
    mlp1_b: Vec<f32>, // (mlp_hid)
    mlp2_w: Vec<f32>, // (mlp_hid)
    mlp2_b: f32,
    has_avx2_fma: bool,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn l2_norm_slice(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12)
}

#[inline]
fn layer_norm(x: &[f32; D_HID], w: &[f32; D_HID], b: &[f32; D_HID], out: &mut [f32; D_HID]) {
    let mut sum = 0.0f32;
    for i in 0..D_HID {
        sum += x[i];
    }
    let mean = sum * (1.0 / D_HID as f32);
    let mut var = 0.0f32;
    for i in 0..D_HID {
        let d = x[i] - mean;
        var += d * d;
    }
    let inv = 1.0 / (var * (1.0 / D_HID as f32) + 1e-5).sqrt();
    for i in 0..D_HID {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Fused AVX2+FMA transposed pointwise matvec + residual add:
/// `x[t][o] += scale * (pw_b[o] + sum_c dw[t][c] * pw_wt[c][o])`
/// Zero horizontal reductions; all 64 output channels stay resident in 8 YMM registers!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn pw_add_transposed_avx2(
    dw: &[[f32; D_HID]],
    pw_wt: &[[f32; D_HID]; D_HID],
    pw_b: &[f32; D_HID],
    scale: f32,
    x: &mut [[f32; D_HID]],
) {
    use std::arch::x86_64::*;
    let vscale = _mm256_set1_ps(scale);
    let b0 = _mm256_loadu_ps(pw_b.as_ptr());
    let b1 = _mm256_loadu_ps(pw_b.as_ptr().add(8));
    let b2 = _mm256_loadu_ps(pw_b.as_ptr().add(16));
    let b3 = _mm256_loadu_ps(pw_b.as_ptr().add(24));
    let b4 = _mm256_loadu_ps(pw_b.as_ptr().add(32));
    let b5 = _mm256_loadu_ps(pw_b.as_ptr().add(40));
    let b6 = _mm256_loadu_ps(pw_b.as_ptr().add(48));
    let b7 = _mm256_loadu_ps(pw_b.as_ptr().add(56));

    for (dwt, xt) in dw.iter().zip(x.iter_mut()) {
        let mut a0 = b0;
        let mut a1 = b1;
        let mut a2 = b2;
        let mut a3 = b3;
        let mut a4 = b4;
        let mut a5 = b5;
        let mut a6 = b6;
        let mut a7 = b7;
        for c in 0..D_HID {
            let v = _mm256_set1_ps(*dwt.get_unchecked(c));
            let wp = pw_wt.get_unchecked(c).as_ptr();
            a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp), a0);
            a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(8)), a1);
            a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(16)), a2);
            a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(24)), a3);
            a4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(32)), a4);
            a5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(40)), a5);
            a6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(48)), a6);
            a7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(56)), a7);
        }
        let xp = xt.as_mut_ptr();
        _mm256_storeu_ps(xp, _mm256_fmadd_ps(vscale, a0, _mm256_loadu_ps(xp)));
        _mm256_storeu_ps(xp.add(8), _mm256_fmadd_ps(vscale, a1, _mm256_loadu_ps(xp.add(8))));
        _mm256_storeu_ps(xp.add(16), _mm256_fmadd_ps(vscale, a2, _mm256_loadu_ps(xp.add(16))));
        _mm256_storeu_ps(xp.add(24), _mm256_fmadd_ps(vscale, a3, _mm256_loadu_ps(xp.add(24))));
        _mm256_storeu_ps(xp.add(32), _mm256_fmadd_ps(vscale, a4, _mm256_loadu_ps(xp.add(32))));
        _mm256_storeu_ps(xp.add(40), _mm256_fmadd_ps(vscale, a5, _mm256_loadu_ps(xp.add(40))));
        _mm256_storeu_ps(xp.add(48), _mm256_fmadd_ps(vscale, a6, _mm256_loadu_ps(xp.add(48))));
        _mm256_storeu_ps(xp.add(56), _mm256_fmadd_ps(vscale, a7, _mm256_loadu_ps(xp.add(56))));
    }
}

/// Fused AVX2+FMA depthwise conv1d (k=3, padding=1) across 64 channels + SiLU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dw_conv3_avx2(
    normed: &[[f32; D_HID]],
    wt: &[[f32; D_HID]; 3],
    b: &[f32; D_HID],
    dw: &mut [[f32; D_HID]],
) {
    use std::arch::x86_64::*;
    let len = normed.len();
    for t in 0..len {
        let mut c = 0usize;
        while c < D_HID {
            let mut acc = _mm256_loadu_ps(b.as_ptr().add(c));
            if t > 0 {
                acc = _mm256_fmadd_ps(
                    _mm256_loadu_ps(normed.get_unchecked(t - 1).as_ptr().add(c)),
                    _mm256_loadu_ps(wt[0].as_ptr().add(c)),
                    acc,
                );
            }
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(normed.get_unchecked(t).as_ptr().add(c)),
                _mm256_loadu_ps(wt[1].as_ptr().add(c)),
                acc,
            );
            if t + 1 < len {
                acc = _mm256_fmadd_ps(
                    _mm256_loadu_ps(normed.get_unchecked(t + 1).as_ptr().add(c)),
                    _mm256_loadu_ps(wt[2].as_ptr().add(c)),
                    acc,
                );
            }
            _mm256_storeu_ps(dw.get_unchecked_mut(t).as_mut_ptr().add(c), acc);
            c += 8;
        }
        let dwt = dw.get_unchecked_mut(t);
        for v in dwt.iter_mut() {
            *v = silu(*v);
        }
    }
}

/// Fused AVX2+FMA depthwise conv1d (k=5, dilation=1 or 2) across 64 channels + SiLU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dw_conv5_avx2(
    normed: &[[f32; D_HID]],
    wt: &[[f32; D_HID]; 5],
    b: &[f32; D_HID],
    dilation: isize,
    dw: &mut [[f32; D_HID]],
) {
    use std::arch::x86_64::*;
    let len = normed.len();
    for t in 0..len {
        let mut c = 0usize;
        while c < D_HID {
            let mut acc = _mm256_loadu_ps(b.as_ptr().add(c));
            for ki in 0..5isize {
                let src = t as isize + (ki - 2) * dilation;
                if src >= 0 && (src as usize) < len {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(normed.get_unchecked(src as usize).as_ptr().add(c)),
                        _mm256_loadu_ps(wt[ki as usize].as_ptr().add(c)),
                        acc,
                    );
                }
            }
            _mm256_storeu_ps(dw.get_unchecked_mut(t).as_mut_ptr().add(c), acc);
            c += 8;
        }
        let dwt = dw.get_unchecked_mut(t);
        for v in dwt.iter_mut() {
            *v = silu(*v);
        }
    }
}

/// Fused AVX2+FMA 256-dim INT8 raw_cos + per-query-token raw_max without f32 vocab tables!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn raw_scores_q8_avx2(
    emb_q8: &[i8],
    raw_sc: &[f32],
    unit_sc: &[f32],
    vocab: usize,
    q_pool_u: &[f32; D_IN],
    q_raw_q16: &[[i16; D_IN]],
    q_raw_sc: &[f32],
    d_ids: &[u32],
    raw_max_out: &mut [f32],
) -> f32 {
    use std::arch::x86_64::*;
    let vmax = vocab - 1;

    // 1) d_sum = sum(emb_q8[id] * raw_sc[id]) in AVX2
    let mut d_sum = [0.0f32; D_IN];
    for &id in d_ids {
        let r = (id as usize).min(vmax);
        let rp = emb_q8.as_ptr().add(r * D_IN);
        let vs = _mm256_set1_ps(*raw_sc.get_unchecked(r));
        let dp = d_sum.as_mut_ptr();
        let mut k = 0usize;
        while k < D_IN {
            let b0 = _mm_loadl_epi64(rp.add(k) as *const __m128i);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
            let b1 = _mm_loadl_epi64(rp.add(k + 8) as *const __m128i);
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
            _mm256_storeu_ps(dp.add(k), _mm256_fmadd_ps(f0, vs, _mm256_loadu_ps(dp.add(k))));
            _mm256_storeu_ps(
                dp.add(k + 8),
                _mm256_fmadd_ps(f1, vs, _mm256_loadu_ps(dp.add(k + 8))),
            );
            k += 16;
        }
    }
    let mut dn_acc = _mm256_setzero_ps();
    let mut rc_acc = _mm256_setzero_ps();
    let dp = d_sum.as_ptr();
    let qp = q_pool_u.as_ptr();
    let mut k = 0usize;
    while k < D_IN {
        let d0 = _mm256_loadu_ps(dp.add(k));
        dn_acc = _mm256_fmadd_ps(d0, d0, dn_acc);
        rc_acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(k)), d0, rc_acc);
        k += 8;
    }
    let hsum_ps = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s1 = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s1);
        let s2 = _mm_add_ps(s1, sh);
        let sh2 = _mm_movehl_ps(sh, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, sh2))
    };
    let dn = hsum_ps(dn_acc).sqrt().max(1e-12);
    let raw_cos = hsum_ps(rc_acc) / dn;

    // 2) raw_max_out[i] = max_j dot_i8_i16(emb_q8[d_ids[j]], q_raw_q16[i]) * unit_sc[d] * q_raw_sc[i]
    for (i, q16) in q_raw_q16.iter().enumerate() {
        let qptr = q16.as_ptr();
        let qsc = *q_raw_sc.get_unchecked(i);
        let mut best = f32::NEG_INFINITY;
        for &id in d_ids {
            let r = (id as usize).min(vmax);
            let bptr = emb_q8.as_ptr().add(r * D_IN);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut j = 0usize;
            while j < D_IN {
                let d0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bptr.add(j) as *const __m128i));
                let q0 = _mm256_loadu_si256(qptr.add(j) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(d0, q0));

                let d1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bptr.add(j + 16) as *const __m128i));
                let q1 = _mm256_loadu_si256(qptr.add(j + 16) as *const __m256i);
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(d1, q1));
                j += 32;
            }
            let sum32 = _mm256_add_epi32(a0, a1);
            let hi = _mm256_extracti128_si256(sum32, 1);
            let lo = _mm256_castsi256_si128(sum32);
            let v1 = _mm_add_epi32(lo, hi);
            let v2 = _mm_add_epi32(v1, _mm_srli_si128(v1, 8));
            let v3 = _mm_add_epi32(v2, _mm_srli_si128(v2, 4));
            let dot = (_mm_cvtsi128_si32(v3) as f32) * (*unit_sc.get_unchecked(r) * qsc);
            if dot > best {
                best = dot;
            }
        }
        *raw_max_out.get_unchecked_mut(i) = best;
    }
    raw_cos
}

/// Fused AVX2+FMA 64-dim similarity matrix: keeps each query vector resident in 8 YMM registers!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sim_matrix_avx2(
    uq: &[[f32; D_HID]],
    ud: &[[f32; D_HID]],
    sim: &mut [f32],
    max_vals: &mut [f32],
    argmax_j: &mut [usize],
) {
    use std::arch::x86_64::*;
    let ld = ud.len();
    for (i, uqi) in uq.iter().enumerate() {
        let qp = uqi.as_ptr();
        let q0 = _mm256_loadu_ps(qp);
        let q1 = _mm256_loadu_ps(qp.add(8));
        let q2 = _mm256_loadu_ps(qp.add(16));
        let q3 = _mm256_loadu_ps(qp.add(24));
        let q4 = _mm256_loadu_ps(qp.add(32));
        let q5 = _mm256_loadu_ps(qp.add(40));
        let q6 = _mm256_loadu_ps(qp.add(48));
        let q7 = _mm256_loadu_ps(qp.add(56));

        let mut best = f32::NEG_INFINITY;
        let mut best_j = 0usize;
        let row_off = i * ld;
        for (j, udj) in ud.iter().enumerate() {
            let dp = udj.as_ptr();
            let mut a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(dp));
            let mut a1 = _mm256_mul_ps(q1, _mm256_loadu_ps(dp.add(8)));
            let mut a2 = _mm256_mul_ps(q2, _mm256_loadu_ps(dp.add(16)));
            let mut a3 = _mm256_mul_ps(q3, _mm256_loadu_ps(dp.add(24)));
            a0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(dp.add(32)), a0);
            a1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(dp.add(40)), a1);
            a2 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(dp.add(48)), a2);
            a3 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(dp.add(56)), a3);
            let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            let hi = _mm256_extractf128_ps(s, 1);
            let lo = _mm256_castps256_ps128(s);
            let v128 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(v128);
            let s2 = _mm_add_ps(v128, sh);
            let sh2 = _mm_movehl_ps(sh, s2);
            let dot = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
            *sim.get_unchecked_mut(row_off + j) = dot;
            if dot > best {
                best = dot;
                best_j = j;
            }
        }
        *max_vals.get_unchecked_mut(i) = best;
        *argmax_j.get_unchecked_mut(i) = best_j;
    }
}

impl EmberCross {
    pub fn is_v2(&self) -> bool {
        self.version == CrossVersion::V2
    }

    pub fn default_top_n(&self) -> usize {
        match self.version {
            CrossVersion::V1 => 20,
            CrossVersion::V2 => 96,
        }
    }

    pub fn load(weights_path: &Path, model_dir: &Path) -> Self {
        Self::load_with_vocab(weights_path, model_dir, None)
    }

    pub fn load_with_vocab(
        weights_path: &Path,
        model_dir: &Path,
        shared_vocab: Option<Arc<QuantizedVocab>>,
    ) -> Self {
        // Reuse StaticEmbedder's INT8 vocab table when available (adds only ~2.1 MiB RAM total!).
        let qvocab = shared_vocab.unwrap_or_else(|| {
            let (emb_q8, raw_sc, unit_sc, rows, dim) =
                read_safetensors_q8(&model_dir.join("model.safetensors"), "embeddings").unwrap();
            Arc::new(QuantizedVocab { emb_q8, raw_sc, unit_sc, rows, dim })
        });
        let vocab = qvocab.rows;
        assert_eq!(qvocab.dim, D_IN);

        let raw = std::fs::read(weights_path).unwrap();
        assert!(raw.len() >= 24, "ember-cross weights file too short");
        let version = match &raw[0..8] {
            b"EMBX0001" => CrossVersion::V1,
            b"EMBX0002" => CrossVersion::V2,
            other => panic!("unsupported ember-cross header: {other:?}"),
        };
        let d_in = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let d_hid = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_feats = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let mlp_hid = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        assert_eq!((d_in, d_hid), (D_IN, D_HID));
        assert!(n_feats <= MAX_FEATS && mlp_hid <= MAX_MLP_HID);

        let mut pos = 24usize;
        let mut read_vec = |n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
                pos += 4;
            }
            v
        };

        let proj = read_vec(D_HID * D_IN);
        let ln1_w: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let ln1_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let dw1_w: [f32; D_HID * 3] = read_vec(D_HID * 3).try_into().unwrap();
        let dw1_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let pw1_w = read_vec(D_HID * D_HID);
        let pw1_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let ln2_w: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let ln2_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let dw2_w: [f32; D_HID * 5] = read_vec(D_HID * 5).try_into().unwrap();
        let dw2_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let pw2_w = read_vec(D_HID * D_HID);
        let pw2_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let res_scale: [f32; 2] = read_vec(2).try_into().unwrap();
        let q_gate_w: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let q_gate_b = read_vec(1)[0];
        let idf_scale = if version == CrossVersion::V2 { read_vec(1)[0] } else { 0.0 };
        let mlp1_w = read_vec(mlp_hid * n_feats);
        let mlp1_b = read_vec(mlp_hid);
        let mlp2_w = read_vec(mlp_hid);
        let mlp2_b = read_vec(1)[0];
        assert_eq!(pos, raw.len());

        // Transpose conv weights ONCE at load time for contiguous 64-wide AVX2+FMA!
        let mut dw1_wt = [[0.0f32; D_HID]; 3];
        for c in 0..D_HID {
            for k in 0..3 {
                dw1_wt[k][c] = dw1_w[c * 3 + k];
            }
        }
        let mut dw2_wt = [[0.0f32; D_HID]; 5];
        for c in 0..D_HID {
            for k in 0..5 {
                dw2_wt[k][c] = dw2_w[c * 5 + k];
            }
        }
        let mut pw1_wt = [[0.0f32; D_HID]; D_HID];
        let mut pw2_wt = [[0.0f32; D_HID]; D_HID];
        for o in 0..D_HID {
            for c in 0..D_HID {
                pw1_wt[c][o] = pw1_w[o * D_HID + c];
                pw2_wt[c][o] = pw2_w[o * D_HID + c];
            }
        }

        // Precompute compact INT8 proj_table (vocab x 64 = 1.89 MiB) in parallel!
        let mut proj_q8 = vec![0i8; vocab * D_HID];
        let mut proj_sc = vec![0.0f32; vocab];
        proj_q8
            .par_chunks_mut(D_HID)
            .zip(proj_sc.par_iter_mut())
            .enumerate()
            .for_each(|(i, (pq, psc))| {
                let rq = &qvocab.emb_q8[i * D_IN..(i + 1) * D_IN];
                let rs = qvocab.raw_sc[i];
                let mut rf = [0.0f32; D_IN];
                for k in 0..D_IN {
                    rf[k] = rq[k] as f32 * rs;
                }
                let mut pf = [0.0f32; D_HID];
                let mut max_abs = 0.0f32;
                for o in 0..D_HID {
                    let v = crate::index::dot_f32(&rf, &proj[o * D_IN..(o + 1) * D_IN]);
                    pf[o] = v;
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let sc = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 / 127.0 };
                let inv = 1.0 / sc;
                for o in 0..D_HID {
                    pq[o] = (pf[o] * inv).round().clamp(-127.0, 127.0) as i8;
                }
                *psc = sc;
            });

        #[cfg(target_arch = "x86_64")]
        let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2_fma = false;

        Self {
            version,
            n_feats,
            mlp_hid,
            qvocab,
            proj_q8,
            proj_sc,
            vocab,
            ln1_w,
            ln1_b,
            dw1_wt,
            dw1_b,
            pw1_wt,
            pw1_b,
            ln2_w,
            ln2_b,
            dw2_wt,
            dw2_b,
            pw2_wt,
            pw2_b,
            res_scale,
            q_gate_w,
            q_gate_b,
            idf_scale,
            mlp1_w,
            mlp1_b,
            mlp2_w,
            mlp2_b,
            has_avx2_fma,
        }
    }

    #[inline]
    fn dequant_proj(&self, id: u32, dst: &mut [f32; D_HID]) {
        let idx = (id as usize).min(self.vocab - 1);
        let row = &self.proj_q8[idx * D_HID..(idx + 1) * D_HID];
        let sc = self.proj_sc[idx];
        for k in 0..D_HID {
            dst[k] = row[k] as f32 * sc;
        }
    }

    fn encode_into(
        &self,
        ids: &[u32],
        x: &mut [[f32; D_HID]],
        normed: &mut [[f32; D_HID]],
        dw: &mut [[f32; D_HID]],
    ) {
        let len = ids.len();
        for (t, &id) in ids.iter().enumerate() {
            self.dequant_proj(id, &mut x[t]);
        }

        // Conv block 1 (k=3, padding=1)
        for t in 0..len {
            layer_norm(&x[t], &self.ln1_w, &self.ln1_b, &mut normed[t]);
        }
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe {
                dw_conv3_avx2(&normed[..len], &self.dw1_wt, &self.dw1_b, &mut dw[..len]);
                pw_add_transposed_avx2(&dw[..len], &self.pw1_wt, &self.pw1_b, self.res_scale[0], &mut x[..len]);
            }
        } else {
            self.block1_scalar(&normed[..len], &mut dw[..len], &mut x[..len]);
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.block1_scalar(&normed[..len], &mut dw[..len], &mut x[..len]);

        // Conv block 2 (k=5, dilation=1 for V1, dilation=2 for V2)
        let dilation = if self.version == CrossVersion::V2 { 2isize } else { 1isize };
        for t in 0..len {
            layer_norm(&x[t], &self.ln2_w, &self.ln2_b, &mut normed[t]);
        }
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2_fma {
            unsafe {
                dw_conv5_avx2(&normed[..len], &self.dw2_wt, &self.dw2_b, dilation, &mut dw[..len]);
                pw_add_transposed_avx2(&dw[..len], &self.pw2_wt, &self.pw2_b, self.res_scale[1], &mut x[..len]);
            }
        } else {
            self.block2_scalar(&normed[..len], dilation, &mut dw[..len], &mut x[..len]);
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.block2_scalar(&normed[..len], dilation, &mut dw[..len], &mut x[..len]);
    }

    fn block1_scalar(&self, normed: &[[f32; D_HID]], dw: &mut [[f32; D_HID]], x: &mut [[f32; D_HID]]) {
        let len = normed.len();
        for t in 0..len {
            for c in 0..D_HID {
                let mut acc = self.dw1_b[c];
                if t > 0 {
                    acc += normed[t - 1][c] * self.dw1_wt[0][c];
                }
                acc += normed[t][c] * self.dw1_wt[1][c];
                if t + 1 < len {
                    acc += normed[t + 1][c] * self.dw1_wt[2][c];
                }
                dw[t][c] = silu(acc);
            }
        }
        let s1 = self.res_scale[0];
        for t in 0..len {
            let mut acc = self.pw1_b;
            for c in 0..D_HID {
                let v = dw[t][c];
                let w = &self.pw1_wt[c];
                for o in 0..D_HID {
                    acc[o] += v * w[o];
                }
            }
            for o in 0..D_HID {
                x[t][o] += s1 * acc[o];
            }
        }
    }

    fn block2_scalar(
        &self,
        normed: &[[f32; D_HID]],
        dilation: isize,
        dw: &mut [[f32; D_HID]],
        x: &mut [[f32; D_HID]],
    ) {
        let len = normed.len();
        for t in 0..len {
            for c in 0..D_HID {
                let mut acc = self.dw2_b[c];
                for ki in 0..5isize {
                    let src = t as isize + (ki - 2) * dilation;
                    if src >= 0 && (src as usize) < len {
                        acc += normed[src as usize][c] * self.dw2_wt[ki as usize][c];
                    }
                }
                dw[t][c] = silu(acc);
            }
        }
        let s2 = self.res_scale[1];
        for t in 0..len {
            let mut acc = self.pw2_b;
            for c in 0..D_HID {
                let v = dw[t][c];
                let w = &self.pw2_wt[c];
                for o in 0..D_HID {
                    acc[o] += v * w[o];
                }
            }
            for o in 0..D_HID {
                x[t][o] += s2 * acc[o];
            }
        }
    }

    /// Precompute query representations ONCE per query (flat IDF = 0.5 when no vault IDF is given).
    pub fn prepare_query(&self, q_ids_full: &[u32]) -> QueryState {
        self.prepare_query_with_idf(q_ids_full, None)
    }

    /// Precompute query representations ONCE per query with optional per-token vault IDF in `[0, 1]`.
    pub fn prepare_query_with_idf(&self, q_ids_full: &[u32], q_idf_opt: Option<&[f32]>) -> QueryState {
        let q_ids: Vec<u32> = q_ids_full.iter().copied().take(MAX_Q).collect();
        let lq = q_ids.len();
        let vmax = self.vocab - 1;

        let mut cq = vec![[0.0f32; D_HID]; lq];
        let mut normed = vec![[0.0f32; D_HID]; lq];
        let mut dw = vec![[0.0f32; D_HID]; lq];
        if lq > 0 {
            self.encode_into(&q_ids, &mut cq, &mut normed, &mut dw);
        }

        let mut g_logits = vec![0.0f32; lq];
        let mut g_max = f32::NEG_INFINITY;
        for i in 0..lq {
            let mut acc = self.q_gate_b;
            for k in 0..D_HID {
                acc += cq[i][k] * self.q_gate_w[k];
            }
            if self.version == CrossVersion::V2 {
                let idf = q_idf_opt.and_then(|s| s.get(i).copied()).unwrap_or(0.5);
                acc += self.idf_scale * idf;
            }
            g_logits[i] = acc;
            if acc > g_max {
                g_max = acc;
            }
        }
        let mut qw = vec![0.0f32; lq];
        let mut g_sum = 0.0f32;
        for i in 0..lq {
            let e = (g_logits[i] - g_max).exp();
            qw[i] = e;
            g_sum += e;
        }
        if g_sum > 0.0 {
            for w in &mut qw {
                *w /= g_sum;
            }
        }

        let mut q_raw_u = Vec::with_capacity(lq);
        let mut q_raw_q16 = Vec::with_capacity(lq);
        let mut q_raw_sc = Vec::with_capacity(lq);
        let mut q_pool = [0.0f32; D_IN];

        for (i, &id) in q_ids.iter().enumerate() {
            let r = (id as usize).min(vmax);
            let rq = &self.qvocab.emb_q8[r * D_IN..(r + 1) * D_IN];
            let rs = self.qvocab.raw_sc[r];
            let us = self.qvocab.unit_sc[r];
            let mut u = [0.0f32; D_IN];
            let mut max_abs = 0.0f32;
            for k in 0..D_IN {
                let uk = rq[k] as f32 * us;
                u[k] = uk;
                let a = uk.abs();
                if a > max_abs {
                    max_abs = a;
                }
                if self.version == CrossVersion::V2 {
                    q_pool[k] += uk * qw[i];
                } else {
                    q_pool[k] += rq[k] as f32 * rs;
                }
            }
            // Quantize unit query vector to i16 in [-16383, 16383] (zero i32 overflow in AVX2 madd!)
            let qsc = if max_abs > 1e-12 { max_abs / 16383.0 } else { 1.0 / 16383.0 };
            let qinv = 1.0 / qsc;
            let mut q16 = [0i16; D_IN];
            for k in 0..D_IN {
                q16[k] = (u[k] * qinv).round().clamp(-16383.0, 16383.0) as i16;
            }
            q_raw_u.push(u);
            q_raw_q16.push(q16);
            q_raw_sc.push(qsc);
        }
        let qn = l2_norm_slice(&q_pool);
        let mut q_pool_u = [0.0f32; D_IN];
        for k in 0..D_IN {
            q_pool_u[k] = q_pool[k] / qn;
        }

        let mut uq = vec![[0.0f32; D_HID]; lq];
        let mut cq_pool = [0.0f32; D_HID];
        for i in 0..lq {
            let inv = 1.0 / l2_norm_slice(&cq[i]);
            let w_pool = if self.version == CrossVersion::V2 { qw[i] } else { 1.0 };
            for k in 0..D_HID {
                cq_pool[k] += cq[i][k] * w_pool;
                uq[i][k] = cq[i][k] * inv;
            }
        }
        let cqn = l2_norm_slice(&cq_pool);
        let mut cq_pool_u = [0.0f32; D_HID];
        for k in 0..D_HID {
            cq_pool_u[k] = cq_pool[k] / cqn;
        }

        QueryState {
            q_ids,
            q_raw_u,
            q_raw_q16,
            q_raw_sc,
            q_pool_u,
            uq,
            cq_pool_u,
            qw,
        }
    }

    fn raw_scores_scalar(&self, qs: &QueryState, d_ids: &[u32], raw_max_out: &mut [f32]) -> f32 {
        let vmax = self.vocab - 1;
        let mut d_sum = [0.0f32; D_IN];
        for &id in d_ids {
            let r = (id as usize).min(vmax);
            let rq = &self.qvocab.emb_q8[r * D_IN..(r + 1) * D_IN];
            let rs = self.qvocab.raw_sc[r];
            for k in 0..D_IN {
                d_sum[k] += rq[k] as f32 * rs;
            }
        }
        let dn = l2_norm_slice(&d_sum);
        let mut raw_cos = 0.0f32;
        for k in 0..D_IN {
            raw_cos += qs.q_pool_u[k] * (d_sum[k] / dn);
        }
        for (i, qu) in qs.q_raw_u.iter().enumerate() {
            let mut best = f32::NEG_INFINITY;
            for &id in d_ids {
                let r = (id as usize).min(vmax);
                let rq = &self.qvocab.emb_q8[r * D_IN..(r + 1) * D_IN];
                let us = self.qvocab.unit_sc[r];
                let mut dot = 0.0f32;
                for k in 0..D_IN {
                    dot += qu[k] * (rq[k] as f32);
                }
                dot *= us;
                if dot > best {
                    best = dot;
                }
            }
            raw_max_out[i] = best;
        }
        raw_cos
    }

    pub fn score_prepared(&self, qs: &QueryState, d_ids_full: &[u32]) -> f32 {
        let d_ids = &d_ids_full[..d_ids_full.len().min(MAX_D)];
        let lq = qs.q_ids.len();
        let ld = d_ids.len();
        if lq == 0 || ld == 0 {
            return -10.0;
        }

        CROSS_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let CrossScratch {
                x,
                normed,
                dw,
                ud,
                sim,
                max_vals,
                raw_max,
                argmax_j,
            } = &mut *sc;

            #[cfg(target_arch = "x86_64")]
            let raw_cos = if self.has_avx2_fma {
                unsafe {
                    raw_scores_q8_avx2(
                        &self.qvocab.emb_q8,
                        &self.qvocab.raw_sc,
                        &self.qvocab.unit_sc,
                        self.vocab,
                        &qs.q_pool_u,
                        &qs.q_raw_q16,
                        &qs.q_raw_sc,
                        d_ids,
                        &mut raw_max[..lq],
                    )
                }
            } else {
                self.raw_scores_scalar(qs, d_ids, &mut raw_max[..lq])
            };
            #[cfg(not(target_arch = "x86_64"))]
            let raw_cos = self.raw_scores_scalar(qs, d_ids, &mut raw_max[..lq]);

            let mut raw_ms_u = 0.0f32;
            let mut raw_ms_w = 0.0f32;
            let mut r_top1 = f32::NEG_INFINITY;
            let mut r_top2 = f32::NEG_INFINITY;
            for i in 0..lq {
                let rv = raw_max[i];
                raw_ms_u += rv;
                raw_ms_w += rv * qs.qw[i];
                if rv > r_top1 {
                    r_top2 = r_top1;
                    r_top1 = rv;
                } else if rv > r_top2 {
                    r_top2 = rv;
                }
            }
            raw_ms_u /= lq as f32;
            let raw_top2 = if lq >= 2 {
                0.5 * (r_top1.clamp(-1.0, 1.0) + r_top2.clamp(-1.0, 1.0))
            } else {
                r_top1.clamp(-1.0, 1.0)
            };

            self.encode_into(d_ids, &mut x[..ld], &mut normed[..ld], &mut dw[..ld]);

            let mut cd_sum = [0.0f32; D_HID];
            for j in 0..ld {
                let inv = 1.0 / l2_norm_slice(&x[j]);
                for k in 0..D_HID {
                    cd_sum[k] += x[j][k];
                    ud[j][k] = x[j][k] * inv;
                }
            }
            let cdn = l2_norm_slice(&cd_sum);
            let mut ctx_cos = 0.0f32;
            for k in 0..D_HID {
                ctx_cos += qs.cq_pool_u[k] * (cd_sum[k] / cdn);
            }

            #[cfg(target_arch = "x86_64")]
            if self.has_avx2_fma {
                unsafe {
                    sim_matrix_avx2(
                        &qs.uq,
                        &ud[..ld],
                        &mut sim[..lq * ld],
                        &mut max_vals[..lq],
                        &mut argmax_j[..lq],
                    );
                }
            } else {
                for i in 0..lq {
                    let uqi = &qs.uq[i];
                    let mut best = f32::NEG_INFINITY;
                    let mut best_j = 0usize;
                    for j in 0..ld {
                        let dot = crate::index::dot_f32(uqi, &ud[j]);
                        sim[i * ld + j] = dot;
                        if dot > best {
                            best = dot;
                            best_j = j;
                        }
                    }
                    max_vals[i] = best;
                    argmax_j[i] = best_j;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for i in 0..lq {
                let uqi = &qs.uq[i];
                let mut best = f32::NEG_INFINITY;
                let mut best_j = 0usize;
                for j in 0..ld {
                    let dot = crate::index::dot_f32(uqi, &ud[j]);
                    sim[i * ld + j] = dot;
                    if dot > best {
                        best = dot;
                        best_j = j;
                    }
                }
                max_vals[i] = best;
                argmax_j[i] = best_j;
            }

            let mut ctx_ms_mean = 0.0f32;
            let mut ctx_ms_min = f32::INFINITY;
            let mut ctx_peak1 = f32::NEG_INFINITY;
            let mut cov_05 = 0.0f32;
            let mut cov_07 = 0.0f32;
            let mut cov_085 = 0.0f32;
            let mut neg_max = f32::NEG_INFINITY;
            for i in 0..lq {
                let mv = max_vals[i];
                let w = qs.qw[i];
                ctx_ms_mean += mv * w;
                if mv < ctx_ms_min {
                    ctx_ms_min = mv;
                }
                if mv > ctx_peak1 {
                    ctx_peak1 = mv;
                }
                cov_05 += sigmoid((mv - 0.5) * 8.0) * w;
                cov_07 += sigmoid((mv - 0.7) * 8.0) * w;
                cov_085 += sigmoid((mv - 0.85) * 10.0) * w;
                if -4.0 * mv > neg_max {
                    neg_max = -4.0 * mv;
                }
            }
            ctx_ms_min = ctx_ms_min.clamp(-1.0, 1.0);
            ctx_peak1 = ctx_peak1.clamp(-1.0, 1.0);
            let mut neg_sum = 0.0f32;
            let mut ctx_ms_low = 0.0f32;
            for i in 0..lq {
                let e = (-4.0 * max_vals[i] - neg_max).exp();
                neg_sum += e;
                ctx_ms_low += e * max_vals[i];
            }
            ctx_ms_low /= neg_sum;

            let (fwd_align, rev_align, order_gap) = if lq > 1 {
                let mut f_acc = 0.0f32;
                let mut r_acc = 0.0f32;
                let mut w_acc = 0.0f32;
                for i in 0..lq - 1 {
                    let jc = argmax_j[i];
                    let j1 = (jc + 1).min(ld - 1);
                    let j2 = (jc + 2).min(ld - 1);
                    let jp = jc.saturating_sub(1);
                    let row = (i + 1) * ld;
                    let pw = if self.version == CrossVersion::V2 {
                        0.5 * (qs.qw[i] + qs.qw[i + 1])
                    } else {
                        1.0
                    };
                    f_acc += sim[row + j1].max(sim[row + j2]) * pw;
                    r_acc += sim[row + jp] * pw;
                    w_acc += pw;
                }
                let denom = w_acc.max(1e-6);
                let fa = f_acc / denom;
                let ra = r_acc / denom;
                (fa, ra, fa - ra)
            } else {
                (0.0, 0.0, 0.0)
            };

            let mut cross_cos = 0.0f32;
            for i in 0..lq {
                let row = i * ld;
                let mut smax = f32::NEG_INFINITY;
                for j in 0..ld {
                    let v = sim[row + j] * (1.0 / 0.15);
                    if v > smax {
                        smax = v;
                    }
                }
                let mut att = [0.0f32; D_HID];
                let mut asum = 0.0f32;
                for j in 0..ld {
                    let e = (sim[row + j] * (1.0 / 0.15) - smax).exp();
                    asum += e;
                    let udj = &ud[j];
                    for k in 0..D_HID {
                        att[k] += e * udj[k];
                    }
                }
                let inv_a = 1.0 / asum;
                for v in &mut att {
                    *v *= inv_a;
                }
                let inv_n = 1.0 / l2_norm_slice(&att);
                let mut dot = 0.0f32;
                for k in 0..D_HID {
                    dot += qs.uq[i][k] * (att[k] * inv_n);
                }
                cross_cos += dot * qs.qw[i];
            }

            let mut feats = [0.0f32; MAX_FEATS];
            match self.version {
                CrossVersion::V1 => {
                    feats[0] = raw_cos;
                    feats[1] = raw_ms_u;
                    feats[2] = ctx_ms_mean;
                    feats[3] = ctx_ms_min;
                    feats[4] = ctx_ms_low;
                    feats[5] = cov_05;
                    feats[6] = cov_07;
                    feats[7] = fwd_align;
                    feats[8] = rev_align;
                    feats[9] = order_gap;
                    feats[10] = ctx_cos;
                    feats[11] = cross_cos;
                }
                CrossVersion::V2 => {
                    // Best 12-token local span density
                    let mut pos_mass = [0.0f32; MAX_D];
                    for i in 0..lq {
                        let mv = max_vals[i];
                        if mv > 0.0 {
                            pos_mass[argmax_j[i]] += qs.qw[i] * mv;
                        }
                    }
                    let local_span = if ld >= SPAN_W {
                        let mut wsum = 0.0f32;
                        for j in 0..SPAN_W {
                            wsum += pos_mass[j];
                        }
                        let mut best_w = wsum;
                        for j in SPAN_W..ld {
                            wsum += pos_mass[j] - pos_mass[j - SPAN_W];
                            if wsum > best_w {
                                best_w = wsum;
                            }
                        }
                        best_w
                    } else {
                        let mut s = 0.0f32;
                        for j in 0..ld {
                            s += pos_mass[j];
                        }
                        s
                    };

                    // Top-4 document-to-query precision
                    let mut top4 = [f32::NEG_INFINITY; 4];
                    for j in 0..ld {
                        let mut dmax = f32::NEG_INFINITY;
                        for i in 0..lq {
                            let v = sim[i * ld + j];
                            if v > dmax {
                                dmax = v;
                            }
                        }
                        if dmax > top4[3] {
                            top4[3] = dmax;
                            let mut k = 3;
                            while k > 0 && top4[k] > top4[k - 1] {
                                top4.swap(k, k - 1);
                                k -= 1;
                            }
                        }
                    }
                    let k4 = ld.min(4);
                    let mut dp_sum = 0.0f32;
                    for k in 0..k4 {
                        dp_sum += top4[k].clamp(-1.0, 1.0);
                    }
                    let doc_prec = dp_sum / (k4 as f32).max(1.0);

                    feats[0] = raw_cos;
                    feats[1] = raw_ms_w;
                    feats[2] = raw_ms_u;
                    feats[3] = raw_top2;
                    feats[4] = ctx_ms_mean;
                    feats[5] = ctx_ms_min;
                    feats[6] = ctx_ms_low;
                    feats[7] = ctx_peak1;
                    feats[8] = cov_05;
                    feats[9] = cov_07;
                    feats[10] = cov_085;
                    feats[11] = fwd_align;
                    feats[12] = rev_align;
                    feats[13] = order_gap;
                    feats[14] = local_span;
                    feats[15] = doc_prec;
                    feats[16] = ctx_cos;
                    feats[17] = cross_cos;
                }
            }

            let mut out = self.mlp2_b;
            for o in 0..self.mlp_hid {
                let w = &self.mlp1_w[o * self.n_feats..(o + 1) * self.n_feats];
                let mut acc = self.mlp1_b[o];
                for k in 0..self.n_feats {
                    acc += feats[k] * w[k];
                }
                out += silu(acc) * self.mlp2_w[o];
            }
            match self.version {
                CrossVersion::V1 => raw_ms_u + 0.5 * raw_cos + 0.6 * (out / 3.0).tanh(),
                CrossVersion::V2 => raw_ms_w + 0.35 * raw_cos + 1.2 * (out / 3.0).tanh(),
            }
        })
    }

    #[allow(dead_code)]
    pub fn score_ids(&self, q_ids_full: &[u32], d_ids_full: &[u32]) -> f32 {
        let qs = self.prepare_query(q_ids_full);
        self.score_prepared(&qs, d_ids_full)
    }

    pub fn score_windowed_prepared(&self, qs: &QueryState, d_ids: &[u32], max_win: usize) -> f32 {
        if d_ids.len() <= MAX_D {
            return self.score_prepared(qs, d_ids);
        }
        let stride = 96usize;
        let mut windows: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < d_ids.len() {
            let end = (start + MAX_D).min(d_ids.len());
            windows.push((start, end));
            if end == d_ids.len() {
                break;
            }
            start += stride;
        }
        if windows.len() <= max_win {
            return windows
                .iter()
                .map(|&(s, e)| self.score_prepared(qs, &d_ids[s..e]))
                .fold(f32::NEG_INFINITY, f32::max);
        }
        let mut scored: Vec<(f32, usize, usize)> = windows
            .iter()
            .map(|&(s, e)| {
                let slice = &d_ids[s..e];
                let mut hits = 0usize;
                for &qt in &qs.q_ids {
                    if slice.contains(&qt) {
                        hits += 1;
                    }
                }
                (hits as f32, s, e)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(max_win)
            .map(|(_, s, e)| self.score_prepared(qs, &d_ids[s..e]))
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Score a batch of candidate token sequences in parallel across CPU cores!
    #[allow(dead_code)]
    pub fn score_batch_prepared(&self, qs: &QueryState, docs: &[&[u32]], max_win: usize) -> Vec<f32> {
        if docs.len() >= 4 && rayon::current_num_threads() > 1 {
            docs.par_iter()
                .map(|d| self.score_windowed_prepared(qs, d, max_win))
                .collect()
        } else {
            docs.iter()
                .map(|d| self.score_windowed_prepared(qs, d, max_win))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn make_random_cross(version: CrossVersion) -> EmberCross {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let vocab = 64;
        let mut emb_q8 = vec![0i8; vocab * D_IN];
        let mut raw_sc = vec![0.0f32; vocab];
        let mut unit_sc = vec![0.0f32; vocab];
        for i in 0..vocab {
            let mut norm2 = 0.0f32;
            for k in 0..D_IN {
                let q = rng.gen_range(-120i8..=120i8);
                emb_q8[i * D_IN + k] = q;
                norm2 += (q as f32) * (q as f32);
            }
            raw_sc[i] = rng.gen_range(0.01..0.05);
            unit_sc[i] = 1.0 / norm2.sqrt().max(1e-12);
        }
        let proj_q8: Vec<i8> = (0..vocab * D_HID).map(|_| rng.gen_range(-120..=120)).collect();
        let proj_sc: Vec<f32> = (0..vocab).map(|_| rng.gen_range(0.005..0.02)).collect();
        let (n_feats, mlp_hid) = match version {
            CrossVersion::V1 => (12, 32),
            CrossVersion::V2 => (18, 48),
        };
        EmberCross {
            version,
            n_feats,
            mlp_hid,
            qvocab: Arc::new(QuantizedVocab { emb_q8, raw_sc, unit_sc, rows: vocab, dim: D_IN }),
            proj_q8,
            proj_sc,
            vocab,
            ln1_w: std::array::from_fn(|_| rng.gen_range(0.5..1.5)),
            ln1_b: std::array::from_fn(|_| rng.gen_range(-0.2..0.2)),
            dw1_wt: std::array::from_fn(|_| std::array::from_fn(|_| rng.gen_range(-0.5..0.5))),
            dw1_b: std::array::from_fn(|_| rng.gen_range(-0.2..0.2)),
            pw1_wt: std::array::from_fn(|_| std::array::from_fn(|_| rng.gen_range(-0.3..0.3))),
            pw1_b: std::array::from_fn(|_| rng.gen_range(-0.2..0.2)),
            ln2_w: std::array::from_fn(|_| rng.gen_range(0.5..1.5)),
            ln2_b: std::array::from_fn(|_| rng.gen_range(-0.2..0.2)),
            dw2_wt: std::array::from_fn(|_| std::array::from_fn(|_| rng.gen_range(-0.5..0.5))),
            dw2_b: std::array::from_fn(|_| rng.gen_range(-0.2..0.2)),
            pw2_wt: std::array::from_fn(|_| std::array::from_fn(|_| rng.gen_range(-0.3..0.3))),
            pw2_b: std::array::from_fn(|_| rng.gen_range(-0.2..0.2)),
            res_scale: [0.5, 0.5],
            q_gate_w: std::array::from_fn(|_| rng.gen_range(-0.3..0.3)),
            q_gate_b: 0.1,
            idf_scale: 1.5,
            mlp1_w: (0..mlp_hid * n_feats).map(|_| rng.gen_range(-0.3..0.3)).collect(),
            mlp1_b: (0..mlp_hid).map(|_| rng.gen_range(-0.1..0.1)).collect(),
            mlp2_w: (0..mlp_hid).map(|_| rng.gen_range(-0.3..0.3)).collect(),
            mlp2_b: 0.05,
            has_avx2_fma: true,
        }
    }

    #[test]
    fn fused_avx2_kernels_match_scalar_reference_v1_and_v2() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        let q: Vec<u32> = (0..12).map(|_| rng.gen_range(0..64u32)).collect();
        let q_idf: Vec<f32> = (0..12).map(|i| (i as f32) / 11.0).collect();
        let d: Vec<u32> = (0..48).map(|_| rng.gen_range(0..64u32)).collect();

        #[cfg(target_arch = "x86_64")]
        let avail = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avail = false;

        for ver in [CrossVersion::V1, CrossVersion::V2] {
            let mut cx = make_random_cross(ver);
            cx.has_avx2_fma = avail;
            let qs_fast = cx.prepare_query_with_idf(&q, Some(&q_idf));
            let s_fast = cx.score_prepared(&qs_fast, &d);

            cx.has_avx2_fma = false;
            let qs_ref = cx.prepare_query_with_idf(&q, Some(&q_idf));
            let s_ref = cx.score_prepared(&qs_ref, &d);

            assert!(
                (s_fast - s_ref).abs() < 2e-3,
                "{ver:?} AVX2/FMA ({s_fast}) diverged from scalar reference ({s_ref})"
            );
        }
    }
}
