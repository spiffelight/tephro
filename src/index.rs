use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use rayon::prelude::*;

/// A growable bitmap, used for tombstones and per-query exclusion masks.
#[derive(Clone, Debug, Default)]
pub struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    pub(crate) fn word(&self, i: usize) -> u64 {
        self.words.get(i).copied().unwrap_or(0)
    }
    pub fn push(&mut self, v: bool) {
        if self.len % 64 == 0 {
            self.words.push(0);
        }
        if v {
            self.words[self.len / 64] |= 1 << (self.len % 64);
        }
        self.len += 1;
    }

    pub fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1 << (i % 64);
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        self.words[i / 64] >> (i % 64) & 1 == 1
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// self |= !other, 64 rows at a time (`other` may be shorter: missing rows count as 0).
    pub fn or_not(&mut self, other: &Bits) {
        for (i, w) in self.words.iter_mut().enumerate() {
            *w |= !other.words.get(i).copied().unwrap_or(0);
        }
    }

    pub fn or(&mut self, other: &Bits) {
        for (w, o) in self.words.iter_mut().zip(&other.words) {
            *w |= *o;
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn any_set(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }
}

#[derive(Clone, Copy, Debug)]
struct Scored(f32, u32);

impl PartialEq for Scored {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Scored {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(o.1.cmp(&self.1))
    }
}

/// Keeps the `k` highest scores.
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Reverse<Scored>>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self { k, heap: BinaryHeap::with_capacity(k + 1) }
    }

    #[inline]
    pub fn push(&mut self, score: f32, row: u32) {
        if self.k == 0 {
            return;
        }
        if self.heap.len() < self.k {
            self.heap.push(Reverse(Scored(score, row)));
        } else if let Some(Reverse(min)) = self.heap.peek() {
            if score > min.0 {
                self.heap.pop();
                self.heap.push(Reverse(Scored(score, row)));
            }
        }
    }

    #[inline]
    pub fn threshold(&self) -> f32 {
        if self.heap.len() < self.k || self.k == 0 {
            0.0
        } else {
            self.heap.peek().map_or(0.0, |Reverse(s)| s.0)
        }
    }

    pub fn merge(mut self, other: TopK) -> TopK {
        for Reverse(s) in other.heap {
            self.push(s.0, s.1);
        }
        self
    }

    /// Highest first.
    pub fn into_sorted(self) -> Vec<(u32, f32)> {
        let mut v: Vec<Scored> = self.heap.into_iter().map(|Reverse(s)| s).collect();
        v.sort_by(|a, b| b.cmp(a));
        v.into_iter().map(|s| (s.1, s.0)).collect()
    }
}

/// Result of a full scan: the top rows plus the score distribution over all live rows,
/// which the decision uses to judge whether the best match stands out.
#[derive(Clone, Debug, Default)]
pub struct Scan {
    pub top: Vec<(u32, f32)>,
    pub mean: f32,
    pub std: f32,
    pub live: usize,
}

const SLAB_MAGIC: &[u8; 8] = b"TPVSLAB1";

/// Contiguous `i8` code backing store supporting either heap-owned vectors or a zero-copy
/// read-only `mmap` slab plus an append-only `tail` for post-open writes.
pub(crate) enum CodeSlab {
    Owned(Vec<i8>),
    Mapped {
        mmap: Arc<memmap2::Mmap>,
        offset: usize,
        len: usize,
        tail: Vec<i8>,
    },
}

impl CodeSlab {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Mapped { len, tail, .. } => *len + tail.len(),
        }
    }

    #[inline]
    fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    #[inline]
    fn mapped_bytes(&self) -> usize {
        match self {
            Self::Owned(_) => 0,
            Self::Mapped { len, .. } => *len,
        }
    }

    #[inline]
    fn tail_bytes(&self) -> usize {
        match self {
            Self::Owned(_) => 0,
            Self::Mapped { tail, .. } => tail.len(),
        }
    }

    #[inline]
    fn push(&mut self, v: i8) {
        match self {
            Self::Owned(buf) => buf.push(v),
            Self::Mapped { tail, .. } => tail.push(v),
        }
    }

    #[inline]
    fn row(&self, row: usize, dim: usize) -> &[i8] {
        let start = row * dim;
        match self {
            Self::Owned(buf) => &buf[start..start + dim],
            Self::Mapped { mmap, offset, len, tail } => {
                if start < *len {
                    // SAFETY: `offset + start + dim <= offset + len <= mmap.len()` is validated
                    // on slab load, and `i8` has alignment 1.
                    unsafe { std::slice::from_raw_parts(mmap.as_ptr().add(*offset + start) as *const i8, dim) }
                } else {
                    let t = start - *len;
                    &tail[t..t + dim]
                }
            }
        }
    }

    #[inline]
    fn write_all_to(&self, w: &mut impl Write) -> Result<()> {
        match self {
            Self::Owned(buf) => {
                let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len()) };
                w.write_all(bytes)?;
            }
            Self::Mapped { mmap, offset, len, tail } => {
                w.write_all(&mmap[*offset..*offset + *len])?;
                if !tail.is_empty() {
                    let bytes = unsafe { std::slice::from_raw_parts(tail.as_ptr() as *const u8, tail.len()) };
                    w.write_all(bytes)?;
                }
            }
        }
        Ok(())
    }
}

/// int8 codes with per-dimension scales, centred on the corpus mean.
/// x_j ≈ mean_j + scale_j * code_j / 127.
pub(crate) struct Quant8 {
    mean: Vec<f32>,
    scale: Vec<f32>,
    codes: CodeSlab,
    zeroed_mapped: HashSet<u32>,
    zero_code: Vec<i8>,
    ivf: Option<IvfQ8>,
    defer_ivf: bool,
}

/// Cache-contiguous coarse-to-fine IVF index over int8 codes (`K` spherical centroids).
struct IvfQ8 {
    k: usize,
    centroids: Vec<f32>,
    offsets: Vec<usize>,
    rows: Vec<u32>,
    codes: CodeSlab,
    indexed_rows: usize,
    overflow_buckets: Vec<Vec<u32>>,
}

impl IvfQ8 {
    fn build(q: &Quant8, dim: usize, n_rows: usize) -> Self {
        let k = if n_rows >= 300_000 {
            512
        } else if n_rows >= 64_000 {
            256
        } else {
            64
        };
        let k = k.min(n_rows.max(1));
        let mut centroids = vec![0.0f32; k * dim];
        for c in 0..k {
            let r = (c * n_rows) / k;
            let mut v = q.decode(r, dim);
            crate::embed::l2_normalize(&mut v);
            centroids[c * dim..(c + 1) * dim].copy_from_slice(&v);
        }
        let sample_step = (n_rows / 4096).max(1);
        let mut sample_vecs: Vec<Vec<f32>> = (0..n_rows)
            .step_by(sample_step)
            .map(|r| q.decode(r, dim))
            .collect();
        for v in &mut sample_vecs {
            crate::embed::l2_normalize(v);
        }
        for _ in 0..2 {
            let mut sums = vec![0.0f32; k * dim];
            let mut counts = vec![0u32; k];
            for v in &sample_vecs {
                let mut best_c = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for c in 0..k {
                    let s = dot_f32(v, &centroids[c * dim..(c + 1) * dim]);
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                counts[best_c] += 1;
                let dst = &mut sums[best_c * dim..(best_c + 1) * dim];
                for j in 0..dim {
                    dst[j] += v[j];
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let dst = &mut centroids[c * dim..(c + 1) * dim];
                    dst.copy_from_slice(&sums[c * dim..(c + 1) * dim]);
                    crate::embed::l2_normalize(dst);
                }
            }
        }
        let cq: Vec<QueryQ8> = (0..k).map(|c| q.prep(&centroids[c * dim..(c + 1) * dim])).collect();
        let assign: Vec<u16> = (0..n_rows)
            .into_par_iter()
            .map(|r| {
                let row = q.row(r, dim);
                let mut best_c = 0u16;
                let mut best_s = f32::NEG_INFINITY;
                for (c, qc) in cq.iter().enumerate() {
                    let s = qc.base + qc.factor * dot_i8_fast(&qc.w, row) as f32;
                    if s > best_s {
                        best_s = s;
                        best_c = c as u16;
                    }
                }
                best_c
            })
            .collect();
        let mut counts = vec![0usize; k];
        for &c in &assign {
            counts[c as usize] += 1;
        }
        let mut offsets = vec![0usize; k + 1];
        for c in 0..k {
            offsets[c + 1] = offsets[c] + counts[c];
        }
        let mut cur = offsets[..k].to_vec();
        let mut rows = vec![0u32; n_rows];
        let mut codes = vec![0i8; n_rows * dim];
        for (r, &c) in assign.iter().enumerate() {
            let pos = cur[c as usize];
            cur[c as usize] += 1;
            rows[pos] = r as u32;
            codes[pos * dim..(pos + 1) * dim].copy_from_slice(q.row(r, dim));
        }
        Self {
            k,
            centroids,
            offsets,
            rows,
            codes: CodeSlab::Owned(codes),
            indexed_rows: n_rows,
            overflow_buckets: vec![Vec::new(); k],
        }
    }

    #[inline]
    fn nearest_centroid(&self, v: &[f32], dim: usize) -> usize {
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for c in 0..self.k {
            let s = dot_f32(v, &self.centroids[c * dim..(c + 1) * dim]);
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        best_c
    }

    fn push_overflow(&mut self, row: u32, v: &[f32], dim: usize) {
        let c = self.nearest_centroid(v, dim);
        self.overflow_buckets[c].push(row);
    }

    fn top_buckets(&self, q: &[f32], dim: usize, nprobe: usize) -> Vec<(usize, f32)> {
        let mut cs: Vec<(usize, f32)> = (0..self.k)
            .map(|c| (c, dot_f32(q, &self.centroids[c * dim..(c + 1) * dim])))
            .collect();
        let take = nprobe.min(self.k);
        cs.select_nth_unstable_by(take.saturating_sub(1), |a, b| b.1.total_cmp(&a.1));
        cs.truncate(take);
        cs
    }
}

enum Store {
    F32(Vec<f32>),
    Q8(Quant8),
}

/// Packed row-major vectors with an exact scan. Rows stay f32 until `int8_threshold`
/// rows, then switch to int8 (4x smaller; bandwidth-bound scan at 100k+).
pub struct VecIndex {
    #[cfg(feature = "ivf-pq")]
    ivf: std::sync::OnceLock<ivf::Index>,
    dim: usize,
    rows: usize,
    store: Store,
    int8_threshold: usize,
    defer_ivf: bool,
    /// Running sum and count of live rows, for `mean` and anisotropic query centering.
    sum: Vec<f64>,
    live: usize,
}

const BLOCK: usize = 2048;
const PARALLEL_ROWS: usize = 4_096;

pub(crate) use crate::compute::{dot_f32, dot_i8_fast};
#[cfg(feature = "ivf-pq")]
use crate::compute::Int8;

pub(crate) struct QueryQ8 {
    base: f32,
    factor: f32,
    w: Vec<i8>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2_inline(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut offset = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while offset + 32 <= len {
        let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(offset).cast()));
        let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(offset).cast()));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(offset + 16).cast()));
        let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(offset + 16).cast()));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
        offset += 32;
    }
    let mut acc = _mm256_add_epi32(acc0, acc1);
    while offset + 16 <= len {
        let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(offset).cast()));
        let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(offset).cast()));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a0, b0));
        offset += 16;
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s1 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s1, _mm_srli_si128(s1, 8));
    let s3 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    let mut total = _mm_cvtsi128_si32(s3);
    while offset < len {
        total += (*ap.add(offset) as i32) * (*bp.add(offset) as i32);
        offset += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_ivf_bucket_avx2(
    ivf: &IvfQ8,
    qz: &Quant8,
    p: &QueryQ8,
    c: usize,
    dim: usize,
    k: usize,
    mask: &Bits,
    any_masked: bool,
) -> (TopK, f64, f64, usize) {
    let mut top = TopK::new(k);
    let (mut sum, mut sq, mut live) = (0.0f64, 0.0f64, 0usize);
    let start = ivf.offsets[c];
    let end = ivf.offsets[c + 1];
    let pw = &p.w;
    let base = p.base;
    let factor = p.factor;
    if !any_masked {
        for pos in start..end {
            let r = *ivf.rows.get_unchecked(pos);
            let code = ivf.codes.row(pos, dim);
            let s = base + factor * dot_i8_avx2_inline(pw, code) as f32;
            sum += s as f64;
            sq += (s as f64) * (s as f64);
            live += 1;
            top.push(s, r);
        }
        for &r in &ivf.overflow_buckets[c] {
            let s = base + factor * dot_i8_avx2_inline(pw, qz.row(r as usize, dim)) as f32;
            sum += s as f64;
            sq += (s as f64) * (s as f64);
            live += 1;
            top.push(s, r);
        }
    } else {
        for pos in start..end {
            let r = *ivf.rows.get_unchecked(pos);
            if mask.get(r as usize) {
                continue;
            }
            let code = ivf.codes.row(pos, dim);
            let s = base + factor * dot_i8_avx2_inline(pw, code) as f32;
            sum += s as f64;
            sq += (s as f64) * (s as f64);
            live += 1;
            top.push(s, r);
        }
        for &r in &ivf.overflow_buckets[c] {
            if mask.get(r as usize) {
                continue;
            }
            let s = base + factor * dot_i8_avx2_inline(pw, qz.row(r as usize, dim)) as f32;
            sum += s as f64;
            sq += (s as f64) * (s as f64);
            live += 1;
            top.push(s, r);
        }
    }
    (top, sum, sq, live)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn best_of_q8_avx2(p: &QueryQ8, qz: &Quant8, dim: usize, rows: &[u32]) -> (u32, f32) {
    let mut best = (rows[0], f32::NEG_INFINITY);
    for &r in rows {
        let s = p.base + p.factor * dot_i8_avx2_inline(&p.w, qz.row(r as usize, dim)) as f32;
        if s > best.1 {
            best = (r, s);
        }
    }
    best
}

/// Reusable per-query row scorer avoiding repeated quantization and CPUID checks across candidates.
pub(crate) enum RowScorer<'a> {
    F32 { q: &'a [f32], data: &'a [f32], dim: usize },
    Q8 { p: QueryQ8, qz: &'a Quant8, dim: usize, avx2: bool },
}

impl<'a> RowScorer<'a> {
    #[inline]
    pub fn best_of(&self, rows: &[u32]) -> (u32, f32) {
        match self {
            RowScorer::F32 { q, data, dim } => {
                let mut best = (rows[0], f32::NEG_INFINITY);
                for &r in rows {
                    let s = dot_f32(q, &data[r as usize * *dim..(r as usize + 1) * *dim]);
                    if s > best.1 {
                        best = (r, s);
                    }
                }
                best
            }
            RowScorer::Q8 { p, qz, dim, avx2 } => {
                #[cfg(target_arch = "x86_64")]
                if *avx2 {
                    return unsafe { best_of_q8_avx2(p, qz, *dim, rows) };
                }
                let _ = avx2;
                let mut best = (rows[0], f32::NEG_INFINITY);
                for &r in rows {
                    let s = p.base + p.factor * dot_i8_fast(&p.w, qz.row(r as usize, *dim)) as f32;
                    if s > best.1 {
                        best = (r, s);
                    }
                }
                best
            }
        }
    }
}

impl Quant8 {
    fn build(data: &[f32], dim: usize) -> Self {
        let rows = data.len() / dim;
        let mut mean = vec![0.0f32; dim];
        for r in data.chunks_exact(dim) {
            mean.iter_mut().zip(r).for_each(|(m, x)| *m += x);
        }
        mean.iter_mut().for_each(|m| *m /= rows.max(1) as f32);
        // Per-dimension scale: the 99.9th percentile of |x - mean| on a sample.
        let step = (rows / 20_000).max(1);
        let mut scale = vec![1e-6f32; dim];
        let mut col = Vec::with_capacity(rows / step + 1);
        for j in 0..dim {
            col.clear();
            col.extend((0..rows).step_by(step).map(|r| (data[r * dim + j] - mean[j]).abs()));
            if col.is_empty() {
                continue;
            }
            let idx = ((col.len() as f32 * 0.999) as usize).min(col.len() - 1);
            let (_, v, _) = col.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
            scale[j] = v.max(1e-6);
        }
        let zero_code: Vec<i8> = (0..dim)
            .map(|j| ((-mean[j] / scale[j]).clamp(-1.0, 1.0) * 127.0).round() as i8)
            .collect();
        let mut codes = Vec::with_capacity(data.len());
        for r in data.chunks_exact(dim) {
            for j in 0..dim {
                let c = ((r[j] - mean[j]) / scale[j]).clamp(-1.0, 1.0) * 127.0;
                codes.push(c.round() as i8);
            }
        }
        Quant8 {
            mean,
            scale,
            codes: CodeSlab::Owned(codes),
            zeroed_mapped: HashSet::new(),
            zero_code,
            ivf: None,
            defer_ivf: false,
        }
    }

    fn push(&mut self, v: &[f32]) {
        let row = (self.codes.len() / v.len()) as u32;
        for j in 0..v.len() {
            let c = ((v[j] - self.mean[j]) / self.scale[j]).clamp(-1.0, 1.0) * 127.0;
            self.codes.push(c.round() as i8);
        }
        if self.defer_ivf {
            return;
        }
        if let Some(ivf) = &mut self.ivf {
            ivf.push_overflow(row, v, v.len());
            let total_rows = row as usize + 1;
            if total_rows - ivf.indexed_rows >= (ivf.indexed_rows / 3).max(8192) {
                let dim = v.len();
                self.ivf = Some(IvfQ8::build(self, dim, total_rows));
            }
        } else if (row as usize + 1) >= 20_000 {
            let dim = v.len();
            self.ivf = Some(IvfQ8::build(self, dim, row as usize + 1));
        }
    }

    fn prep(&self, q: &[f32]) -> QueryQ8 {
        let base: f32 = q.iter().zip(&self.mean).map(|(a, b)| a * b).sum();
        let w: Vec<f32> = q.iter().zip(&self.scale).map(|(a, s)| a * s).collect();
        let t = w.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-12);
        QueryQ8 {
            base,
            factor: t / (127.0 * 127.0),
            w: w.iter().map(|x| (x / t * 127.0).round() as i8).collect(),
        }
    }

    #[inline]
    fn row(&self, row: usize, dim: usize) -> &[i8] {
        if !self.zeroed_mapped.is_empty() && self.zeroed_mapped.contains(&(row as u32)) {
            return &self.zero_code;
        }
        self.codes.row(row, dim)
    }

    /// q · decode(row), without allocating: q·mean + Σ q_j·scale_j·code_j / 127.
    fn dot_decoded(&self, q: &[f32], row: usize, dim: usize) -> f32 {
        let codes = self.row(row, dim);
        let mut base = 0.0f32;
        let mut s = 0.0f32;
        for j in 0..dim {
            base += q[j] * self.mean[j];
            s += (q[j] * self.scale[j]) * (codes[j] as f32);
        }
        base + s * (1.0 / 127.0)
    }

    fn dot_decoded_prepped(&self, base: f32, q_scaled: &[f32], row: usize, dim: usize) -> f32 {
        let codes = self.row(row, dim);
        let mut acc = [0.0f32; 8];
        let mut j = 0usize;
        while j + 8 <= dim {
            for k in 0..8 {
                acc[k] += q_scaled[j + k] * (codes[j + k] as f32);
            }
            j += 8;
        }
        let mut s: f32 = acc.iter().sum();
        while j < dim {
            s += q_scaled[j] * (codes[j] as f32);
            j += 1;
        }
        base + s
    }

    fn decode(&self, row: usize, dim: usize) -> Vec<f32> {
        self.row(row, dim)
            .iter()
            .enumerate()
            .map(|(j, c)| self.mean[j] + self.scale[j] * *c as f32 / 127.0)
            .collect()
    }
}

impl VecIndex {
    pub fn new(dim: usize, int8_threshold: usize) -> Self {
        Self {
            #[cfg(feature = "ivf-pq")]
            ivf: std::sync::OnceLock::new(),
            dim, rows: 0, store: Store::F32(Vec::new()), int8_threshold, defer_ivf: false, sum: vec![0.0; dim], live: 0 }
    }

    /// Defer IVF construction during bulk loads (`load_notes` / `open`), then call `finalize_ivf` once.
    pub(crate) fn set_defer_ivf(&mut self, defer: bool) {
        self.defer_ivf = defer;
        if let Store::Q8(q) = &mut self.store {
            q.defer_ivf = defer;
        }
    }

    /// Build the cache-contiguous IVF index once after bulk loading completes.
    pub(crate) fn finalize_ivf(&mut self) {
        self.defer_ivf = false;
        if let Store::Q8(q) = &mut self.store {
            q.defer_ivf = false;
            if self.rows >= 16_384 {
                q.ivf = Some(IvfQ8::build(q, self.dim, self.rows));
            }
        }
    }

    /// Mean of the live rows (zero rows removed by `zero_row` excluded), and how many there are.
    pub fn mean(&self) -> (Vec<f32>, usize) {
        let n = self.live.max(1) as f64;
        (self.sum.iter().map(|s| (s / n) as f32).collect(), self.live)
    }

    /// Shrinkage-weighted effective corpus mean (`0` below 20 live rows, ramping smoothly
    /// via `live / (live + 40)` so tiny vaults aren't distorted while medium/large vaults
    /// have their shared house-style / repeated-speaker cone projected out).
    pub fn effective_mean(&self) -> Option<Vec<f32>> {
        if self.live < 20 {
            return None;
        }
        let (mut mu, live) = self.mean();
        let w = live as f32 / (live as f32 + 40.0);
        for m in &mut mu {
            *m *= w;
        }
        Some(mu)
    }

    /// Center a query vector against the corpus mean ("All-but-the-Top" common-mode removal)
    /// and re-normalize so single-pass `scan` suppresses ubiquitous vault chatter at zero
    /// extra scan bandwidth.
    pub fn center_query(&self, q: &[f32]) -> Vec<f32> {
        let Some(mu) = self.effective_mean() else { return q.to_vec() };
        if q.iter().all(|x| *x == 0.0) {
            return q.to_vec();
        }
        let mut cq: Vec<f32> = q.iter().zip(&mu).map(|(a, m)| a - m).collect();
        crate::embed::l2_normalize(&mut cq);
        cq
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn is_int8(&self) -> bool {
        matches!(self.store, Store::Q8(_))
    }

    pub fn is_mapped(&self) -> bool {
        match &self.store {
            Store::Q8(q) => q.codes.is_mapped(),
            Store::F32(_) => false,
        }
    }

    /// Bytes currently backed by zero-copy read-only `mmap` (both Q8 codes and IVF codes).
    pub fn mapped_bytes(&self) -> usize {
        match &self.store {
            Store::Q8(q) => q.codes.mapped_bytes() + q.ivf.as_ref().map_or(0, |i| i.codes.mapped_bytes()),
            Store::F32(_) => 0,
        }
    }

    /// Heap bytes appended since the last `mmap` slab checkpoint.
    pub fn tail_bytes(&self) -> usize {
        match &self.store {
            Store::Q8(q) => q.codes.tail_bytes(),
            Store::F32(_) => 0,
        }
    }

    /// Persist a quantized (`Q8`) index in a custom row permutation `row_order` (used when
    /// live notes were appended out of `stat_walk` path order), so the next `open()` hits the
    /// zero-copy `mmap` slab immediately.
    pub fn save_slab_reordered(&self, path: &Path, fingerprint: u64, row_order: &[usize]) -> Result<bool> {
        let Store::Q8(q) = &self.store else {
            return Ok(false);
        };
        if row_order.len() == self.rows && row_order.iter().enumerate().all(|(i, &r)| i == r) {
            return self.save_slab(path, fingerprint);
        }
        let dim = self.dim;
        let mut codes = Vec::with_capacity(row_order.len() * dim);
        for &r in row_order {
            codes.extend_from_slice(q.row(r, dim));
        }
        let mut sum = vec![0.0f64; dim];
        let mut live = 0usize;
        for &r in row_order {
            let v = q.decode(r, dim);
            if v.iter().any(|x| *x != 0.0) {
                sum.iter_mut().zip(&v).for_each(|(s, x)| *s += *x as f64);
                live += 1;
            }
        }
        let mut rq = Quant8 {
            mean: q.mean.clone(),
            scale: q.scale.clone(),
            codes: CodeSlab::Owned(codes),
            zeroed_mapped: HashSet::new(),
            zero_code: q.zero_code.clone(),
            ivf: None,
            defer_ivf: false,
        };
        if row_order.len() >= 16_384 {
            rq.ivf = Some(IvfQ8::build(&rq, dim, row_order.len()));
        }
        let tmp_idx = VecIndex {
            #[cfg(feature = "ivf-pq")]
            ivf: std::sync::OnceLock::new(),
            dim,
            rows: row_order.len(),
            store: Store::Q8(rq),
            int8_threshold: self.int8_threshold,
            defer_ivf: false,
            sum,
            live,
        };
        tmp_idx.save_slab(path, fingerprint)
    }

    /// Persist a quantized (`Q8`) index — including pre-built `IvfQ8` buckets when present —
    /// into a single zero-copy `TPVSLAB1` binary file suitable for instant `mmap` reopen.
    /// Returns `Ok(false)` without writing if the index is not yet quantized (`Store::F32`).
    pub fn save_slab(&self, path: &Path, fingerprint: u64) -> Result<bool> {
        let Store::Q8(q) = &self.store else {
            return Ok(false);
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let dim = self.dim;
        let rows = self.rows;
        // Rebuild IVF cleanly if overflow buckets accumulated or zeroed rows exist so the saved
        // slab is compact, contiguous, and zero-overflow.
        let owned_ivf = match &q.ivf {
            Some(ivf) if ivf.indexed_rows == rows && ivf.overflow_buckets.iter().all(Vec::is_empty) => None,
            Some(_) => Some(IvfQ8::build(q, dim, rows)),
            None if rows >= 16_384 => Some(IvfQ8::build(q, dim, rows)),
            None => None,
        };
        let ivf_ref = owned_ivf.as_ref().or(q.ivf.as_ref());
        let has_ivf: u32 = if ivf_ref.is_some() { 1 } else { 0 };
        let ivf_k: u32 = ivf_ref.map_or(0, |i| i.k as u32);
        let ivf_rows_n: u32 = ivf_ref.map_or(0, |i| i.indexed_rows as u32);

        let mut header = Vec::with_capacity(64 + dim * 16);
        header.extend_from_slice(SLAB_MAGIC);
        header.extend_from_slice(&fingerprint.to_le_bytes());
        header.extend_from_slice(&(dim as u32).to_le_bytes());
        header.extend_from_slice(&(rows as u32).to_le_bytes());
        header.extend_from_slice(&(self.live as u32).to_le_bytes());
        header.extend_from_slice(&has_ivf.to_le_bytes());
        header.extend_from_slice(&ivf_k.to_le_bytes());
        header.extend_from_slice(&ivf_rows_n.to_le_bytes());
        for &s in &self.sum {
            header.extend_from_slice(&s.to_le_bytes());
        }
        for &m in &q.mean {
            header.extend_from_slice(&m.to_le_bytes());
        }
        for &sc in &q.scale {
            header.extend_from_slice(&sc.to_le_bytes());
        }
        // Align Q8 codes to 8 bytes.
        while header.len() % 8 != 0 {
            header.push(0);
        }

        let mut ivf_meta = Vec::new();
        if let Some(ivf) = ivf_ref {
            for &c in &ivf.centroids {
                ivf_meta.extend_from_slice(&c.to_le_bytes());
            }
            for &off in &ivf.offsets {
                ivf_meta.extend_from_slice(&(off as u64).to_le_bytes());
            }
            for &r in &ivf.rows {
                ivf_meta.extend_from_slice(&r.to_le_bytes());
            }
            while ivf_meta.len() % 8 != 0 {
                ivf_meta.push(0);
            }
        }

        let header_hash = crate::embed::fnv1a(&header) ^ crate::embed::fnv1a(&ivf_meta).rotate_left(17);

        let tmp = path.with_extension("slab.tmp");
        {
            let file = std::fs::File::create(&tmp)?;
            let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
            w.write_all(&header)?;
            if q.zeroed_mapped.is_empty() {
                q.codes.write_all_to(&mut w)?;
            } else {
                for r in 0..rows {
                    let row = q.row(r, dim);
                    let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, dim) };
                    w.write_all(bytes)?;
                }
            }
            if let Some(ivf) = ivf_ref {
                // Pad between q8 codes and ivf_meta to 8 bytes.
                let pad = (8 - ((rows * dim) % 8)) % 8;
                if pad > 0 {
                    w.write_all(&[0u8; 8][..pad])?;
                }
                w.write_all(&ivf_meta)?;
                ivf.codes.write_all_to(&mut w)?;
            }
            w.write_all(&header_hash.to_le_bytes())?;
            w.flush()?;
            w.into_inner()?.sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(true)
    }

    /// Memory-map a `TPVSLAB1` vector + IVF slab zero-copy.
    /// Returns `Ok(None)` if the file is missing, truncated, corrupt, or has a mismatched fingerprint.
    pub fn load_mmap_slab(path: &Path, expected_fingerprint: u64, int8_threshold: usize) -> Result<Option<Self>> {
        let Ok(file) = std::fs::File::open(path) else {
            return Ok(None);
        };
        let meta = file.metadata()?;
        if meta.len() < 48 {
            return Ok(None);
        }
        // SAFETY: Slab files are immutable once renamed into place; generation-named files ensure
        // active mappings are never truncated or overwritten while mapped.
        let mmap = Arc::new(unsafe { memmap2::Mmap::map(&file)? });
        let b = &mmap[..];
        if &b[0..8] != SLAB_MAGIC {
            return Ok(None);
        }
        let fingerprint = u64::from_le_bytes(b[8..16].try_into().unwrap());
        if fingerprint != expected_fingerprint {
            return Ok(None);
        }
        let dim = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        let live = u32::from_le_bytes(b[24..28].try_into().unwrap()) as usize;
        let has_ivf = u32::from_le_bytes(b[28..32].try_into().unwrap());
        let ivf_k = u32::from_le_bytes(b[32..36].try_into().unwrap()) as usize;
        let ivf_rows_n = u32::from_le_bytes(b[36..40].try_into().unwrap()) as usize;
        if dim == 0 || live > rows || (has_ivf != 0 && has_ivf != 1) {
            return Ok(None);
        }

        let mut pos = 40usize;
        let sum_bytes = dim.checked_mul(8).ok_or_else(|| anyhow::anyhow!("dim overflow"))?;
        let f32_bytes = dim.checked_mul(4).ok_or_else(|| anyhow::anyhow!("dim overflow"))?;
        if pos + sum_bytes + f32_bytes * 2 > b.len() {
            return Ok(None);
        }
        let sum: Vec<f64> = b[pos..pos + sum_bytes]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        pos += sum_bytes;
        let mean: Vec<f32> = b[pos..pos + f32_bytes]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        pos += f32_bytes;
        let scale: Vec<f32> = b[pos..pos + f32_bytes]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        pos += f32_bytes;
        while pos % 8 != 0 {
            pos += 1;
        }
        let header_end = pos;
        let q8_len = rows.checked_mul(dim).ok_or_else(|| anyhow::anyhow!("rows*dim overflow"))?;
        let q8_off = pos;
        pos = pos.checked_add(q8_len).ok_or_else(|| anyhow::anyhow!("q8 overflow"))?;
        if pos + 8 > b.len() {
            return Ok(None);
        }

        let mut ivf_meta_slice: &[u8] = &[];
        let ivf = if has_ivf == 1 {
            let pad = (8 - (q8_len % 8)) % 8;
            pos += pad;
            let ivf_meta_start = pos;
            let cent_bytes = ivf_k.checked_mul(dim).and_then(|x| x.checked_mul(4)).unwrap_or(usize::MAX);
            let off_bytes = (ivf_k + 1).checked_mul(8).unwrap_or(usize::MAX);
            let rows_bytes = ivf_rows_n.checked_mul(4).unwrap_or(usize::MAX);
            if ivf_k == 0 || ivf_rows_n != rows || pos.saturating_add(cent_bytes).saturating_add(off_bytes).saturating_add(rows_bytes) > b.len() {
                return Ok(None);
            }
            let centroids: Vec<f32> = b[pos..pos + cent_bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += cent_bytes;
            let offsets: Vec<usize> = b[pos..pos + off_bytes]
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as usize)
                .collect();
            pos += off_bytes;
            if offsets.last().copied() != Some(ivf_rows_n) || offsets.windows(2).any(|w| w[0] > w[1]) {
                return Ok(None);
            }
            let ivf_rows_vec: Vec<u32> = b[pos..pos + rows_bytes]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += rows_bytes;
            while pos % 8 != 0 {
                pos += 1;
            }
            ivf_meta_slice = &b[ivf_meta_start..pos];
            let ivf_codes_off = pos;
            let ivf_codes_len = ivf_rows_n.checked_mul(dim).unwrap_or(usize::MAX);
            pos = pos.saturating_add(ivf_codes_len);
            if pos + 8 != b.len() {
                return Ok(None);
            }
            Some(IvfQ8 {
                k: ivf_k,
                centroids,
                offsets,
                rows: ivf_rows_vec,
                codes: CodeSlab::Mapped {
                    mmap: Arc::clone(&mmap),
                    offset: ivf_codes_off,
                    len: ivf_codes_len,
                    tail: Vec::new(),
                },
                indexed_rows: ivf_rows_n,
                overflow_buckets: vec![Vec::new(); ivf_k],
            })
        } else {
            if pos + 8 != b.len() {
                return Ok(None);
            }
            None
        };

        let expected_hash = crate::embed::fnv1a(&b[..header_end]) ^ crate::embed::fnv1a(ivf_meta_slice).rotate_left(17);
        let stored_hash = u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap());
        if expected_hash != stored_hash {
            return Ok(None);
        }

        let zero_code: Vec<i8> = (0..dim)
            .map(|j| ((-mean[j] / scale[j]).clamp(-1.0, 1.0) * 127.0).round() as i8)
            .collect();
        let q = Quant8 {
            mean,
            scale,
            codes: CodeSlab::Mapped {
                mmap,
                offset: q8_off,
                len: q8_len,
                tail: Vec::new(),
            },
            zeroed_mapped: HashSet::new(),
            zero_code,
            ivf,
            defer_ivf: false,
        };
        Ok(Some(Self {
            #[cfg(feature = "ivf-pq")]
            ivf: std::sync::OnceLock::new(),
            dim,
            rows,
            store: Store::Q8(q),
            int8_threshold,
            defer_ivf: false,
            sum,
            live,
        }))
    }

    /// Bytes held by the vectors themselves.
    pub fn bytes(&self) -> usize {
        match &self.store {
            Store::F32(d) => d.len() * 4,
            Store::Q8(q) => q.codes.len() + q.mean.len() * 8,
        }
    }

    pub fn push(&mut self, v: &[f32]) -> u32 {
        assert_eq!(v.len(), self.dim);
        self.sum.iter_mut().zip(v).for_each(|(s, x)| *s += *x as f64);
        self.live += 1;
        match &mut self.store {
            Store::F32(d) => d.extend_from_slice(v),
            Store::Q8(q) => q.push(v),
        }
        self.rows += 1;
        #[cfg(feature = "ivf-pq")]
        self.invalidate_delta();
        if self.rows == self.int8_threshold {
            self.quantize();
        }
        (self.rows - 1) as u32
    }

    /// Switch to int8 now (normally automatic at the threshold).
    pub fn quantize(&mut self) {
        if let Store::F32(d) = &self.store {
            let mut q = Quant8::build(d, self.dim);
            q.defer_ivf = self.defer_ivf;
            if !self.defer_ivf && self.rows >= 16_384 {
                q.ivf = Some(IvfQ8::build(&q, self.dim, self.rows));
            }
            self.store = Store::Q8(q);
        }
    }

    /// Overwrite a row with zeros (used by `forget`, together with the tombstone bit).
    pub fn zero_row(&mut self, row: usize) {
        let dim = self.dim;
        #[cfg(feature = "ivf-pq")]
        self.ivf.take();
        let old = self.row_f32(row);
        if old.iter().any(|x| *x != 0.0) {
            self.sum.iter_mut().zip(&old).for_each(|(s, x)| *s -= *x as f64);
            self.live = self.live.saturating_sub(1);
        }
        match &mut self.store {
            Store::F32(d) => d[row * dim..(row + 1) * dim].iter_mut().for_each(|x| *x = 0.0),
            Store::Q8(q) => match &mut q.codes {
                CodeSlab::Owned(buf) => {
                    for j in 0..dim {
                        buf[row * dim + j] = q.zero_code[j];
                    }
                }
                CodeSlab::Mapped { len, tail, .. } => {
                    let start = row * dim;
                    if start < *len {
                        q.zeroed_mapped.insert(row as u32);
                    } else {
                        let t = start - *len;
                        for j in 0..dim {
                            tail[t + j] = q.zero_code[j];
                        }
                    }
                }
            },
        }
    }

    /// One row as f32 (decoded from int8 when quantized).
    pub fn row_f32(&self, row: usize) -> Vec<f32> {
        match &self.store {
            Store::F32(d) => d[row * self.dim..(row + 1) * self.dim].to_vec(),
            Store::Q8(q) => q.decode(row, self.dim),
        }
    }

    /// Similarity of the query to one row.
    pub fn score_row(&self, q: &[f32], row: usize) -> f32 {
        match &self.store {
            Store::F32(d) => dot_f32(q, &d[row * self.dim..(row + 1) * self.dim]),
            Store::Q8(qz) => qz.dot_decoded(q, row, self.dim),
        }
    }

    /// Centered cosine similarity `(x - μ_eff) · (q - μ_eff) / (||x - μ_eff|| ||q - μ_eff||)`
    /// for one row; falls back to `score_row` on small vaults (`live < 20`).
    pub fn score_row_centered(&self, q: &[f32], row: usize) -> f32 {
        let Some(mu) = self.effective_mean() else { return self.score_row(q, row) };
        let mut cq: Vec<f32> = q.iter().zip(&mu).map(|(a, m)| a - m).collect();
        let qn = cq.iter().map(|x| x * x).sum::<f32>().sqrt();
        if qn < 1e-9 {
            return 0.0;
        }
        for v in &mut cq {
            *v /= qn;
        }
        let xr = self.row_f32(row);
        let (mut dot, mut rn2) = (0.0f32, 0.0f32);
        for j in 0..self.dim {
            let xc = xr[j] - mu[j];
            dot += xc * cq[j];
            rn2 += xc * xc;
        }
        if rn2 < 1e-18 { 0.0 } else { dot / rn2.sqrt() }
    }

    /// Precompute a reusable query scorer once per query to score many rows with zero per-row allocs.
    pub(crate) fn prep_scorer<'a>(&'a self, q: &'a [f32]) -> RowScorer<'a> {
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        match &self.store {
            Store::F32(d) => RowScorer::F32 { q, data: d, dim: self.dim },
            Store::Q8(qz) => RowScorer::Q8 { p: qz.prep(q), qz, dim: self.dim, avx2 },
        }
    }

    /// Exact scan over all rows not set in `mask` (uses cache-contiguous IVF for Q8 >= 16k rows).
    pub fn scan(&self, q: &[f32], k: usize, mask: &Bits) -> Scan {
        let nprobe = match &self.store {
            Store::Q8(qz) => match qz.ivf.as_ref().map(|i| i.k) {
                Some(c) if c >= 512 => 32,
                Some(c) if c >= 256 => 26,
                _ => 22,
            },
            _ => 22,
        };
        self.scan_probe(q, k, mask, nprobe)
    }

    /// Fast coarse-probed scan for near-duplicate checks during `remember()`.
    pub fn scan_near_dup(&self, q: &[f32], k: usize, mask: &Bits) -> Scan {
        self.scan_probe(q, k, mask, 6)
    }

    fn scan_probe(&self, q: &[f32], k: usize, mask: &Bits, nprobe: usize) -> Scan {
        match &self.store {
            Store::F32(d) => {
                let dim = self.dim;
                self.scan_with(|r| dot_f32(q, &d[r * dim..(r + 1) * dim]), k, mask)
            }
            Store::Q8(qz) => {
                let p = qz.prep(q);
                let dim = self.dim;
                if let Some(ivf) = &qz.ivf {
                    let buckets = ivf.top_buckets(q, dim, nprobe);
                    let any_masked = mask.any_set();
                    #[cfg(target_arch = "x86_64")]
                    let has_avx2 = is_x86_feature_detected!("avx2");
                    #[cfg(not(target_arch = "x86_64"))]
                    let has_avx2 = false;

                    let probe_one = |&(c, _): &(usize, f32)| {
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2 {
                            return unsafe { scan_ivf_bucket_avx2(ivf, qz, &p, c, dim, k, mask, any_masked) };
                        }
                        let mut top = TopK::new(k);
                        let (mut sum, mut sq, mut live) = (0.0f64, 0.0f64, 0usize);
                        let start = ivf.offsets[c];
                        let end = ivf.offsets[c + 1];
                        for pos in start..end {
                            let r = ivf.rows[pos];
                            if any_masked && mask.get(r as usize) {
                                continue;
                            }
                            let code = ivf.codes.row(pos, dim);
                            let s = p.base + p.factor * dot_i8_fast(&p.w, code) as f32;
                            sum += s as f64;
                            sq += (s as f64) * (s as f64);
                            live += 1;
                            top.push(s, r);
                        }
                        for &r in &ivf.overflow_buckets[c] {
                            if any_masked && mask.get(r as usize) {
                                continue;
                            }
                            let s = p.base + p.factor * dot_i8_fast(&p.w, qz.row(r as usize, dim)) as f32;
                            sum += s as f64;
                            sq += (s as f64) * (s as f64);
                            live += 1;
                            top.push(s, r);
                        }
                        (top, sum, sq, live)
                    };
                    let merge = |a: (TopK, f64, f64, usize), b: (TopK, f64, f64, usize)| {
                        (a.0.merge(b.0), a.1 + b.1, a.2 + b.2, a.3 + b.3)
                    };
                    let (top, sum, sq, live) = if self.rows >= 16_384 && buckets.len() >= 8 && rayon::current_num_threads() > 1 {
                        buckets.par_iter().map(probe_one).reduce(|| (TopK::new(k), 0.0, 0.0, 0), merge)
                    } else {
                        buckets.iter().map(probe_one).fold((TopK::new(k), 0.0, 0.0, 0), merge)
                    };
                    let mut top_sorted = top.into_sorted();
                    let q_base = dot_f32(q, &qz.mean);
                    let q_scaled: Vec<f32> = q.iter().zip(&qz.scale).map(|(a, sc)| a * sc * (1.0 / 127.0)).collect();
                    for (row, score) in top_sorted.iter_mut() {
                        *score = qz.dot_decoded_prepped(q_base, &q_scaled, *row as usize, dim);
                    }
                    top_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let mean = if live > 0 { sum / live as f64 } else { 0.0 };
                    let var = if live > 1 { (sq / live as f64 - mean * mean).max(0.0) } else { 0.0 };
                    return Scan { top: top_sorted, mean: mean as f32, std: var.sqrt() as f32, live: self.live };
                }
                let mut s = self.scan_with(|r| p.base + p.factor * dot_i8_fast(&p.w, qz.row(r, dim)) as f32, k, mask);
                for (row, score) in s.top.iter_mut() {
                    *score = qz.dot_decoded(q, *row as usize, dim);
                }
                s.top.sort_by(|a, b| b.1.total_cmp(&a.1));
                s
            }
        }
    }

    /// Anisotropy-corrected scan: scans with the mean-centered unit query at 1x memory
    /// bandwidth (suppressing common-mode speaker/style background), then re-scores the
    /// shortlist with exact doubly-centered cosine.
    pub fn scan_centered(&self, q: &[f32], k: usize, mask: &Bits) -> Scan {
        self.scan_centered_probe(q, k, mask, 24)
    }

    /// Coarse-probed centered scan for `remember()` similar-note lookup.
    pub fn scan_centered_near_dup(&self, q: &[f32], k: usize, mask: &Bits) -> Scan {
        self.scan_centered_probe(q, k, mask, 6)
    }

    fn scan_centered_probe(&self, q: &[f32], k: usize, mask: &Bits, nprobe: usize) -> Scan {
        let Some(mu) = self.effective_mean() else { return self.scan_probe(q, k, mask, nprobe) };
        if q.iter().all(|x| *x == 0.0) {
            return self.scan_probe(q, k, mask, nprobe);
        }
        let mut cq: Vec<f32> = q.iter().zip(&mu).map(|(a, m)| a - m).collect();
        crate::embed::l2_normalize(&mut cq);
        let mut s = self.scan_probe(&cq, k, mask, nprobe);
        for (row, score) in s.top.iter_mut() {
            let xr = self.row_f32(*row as usize);
            let (mut dot, mut rn2) = (0.0f32, 0.0f32);
            for j in 0..self.dim {
                let xc = xr[j] - mu[j];
                dot += xc * cq[j];
                rn2 += xc * xc;
            }
            *score = if rn2 < 1e-18 { 0.0 } else { dot / rn2.sqrt() };
        }
        s.top.sort_by(|a, b| b.1.total_cmp(&a.1));
        s
    }

    fn scan_with<F: Fn(usize) -> f32 + Sync>(&self, f: F, k: usize, mask: &Bits) -> Scan {
        let n = self.rows;
        let block = |b: usize| {
            let mut top = TopK::new(k);
            let (mut sum, mut sq, mut live) = (0.0f64, 0.0f64, 0usize);
            for r in b * BLOCK..((b + 1) * BLOCK).min(n) {
                if mask.get(r) {
                    continue;
                }
                let s = f(r);
                sum += s as f64;
                sq += (s as f64) * (s as f64);
                live += 1;
                top.push(s, r as u32);
            }
            (top, sum, sq, live)
        };
        let blocks = n.div_ceil(BLOCK);
        let merge = |a: (TopK, f64, f64, usize), b: (TopK, f64, f64, usize)| (a.0.merge(b.0), a.1 + b.1, a.2 + b.2, a.3 + b.3);
        let (top, sum, sq, live) = if n >= PARALLEL_ROWS {
            (0..blocks).into_par_iter().map(block).reduce(|| (TopK::new(k), 0.0, 0.0, 0), merge)
        } else {
            (0..blocks).map(block).fold((TopK::new(k), 0.0, 0.0, 0), merge)
        };
        let mean = if live > 0 { sum / live as f64 } else { 0.0 };
        let var = if live > 1 { (sq / live as f64 - mean * mean).max(0.0) } else { 0.0 };
        Scan { top: top.into_sorted(), mean: mean as f32, std: var.sqrt() as f32, live }
    }
}

// A derived index for the 256-dimensional static model. The canonical
// vectors and row numbers stay untouched. Other dimensions use full scans.
#[cfg(feature = "ivf-pq")]
mod ivf {
    use super::*;
    use crate::compute::{NativeProduct, ProductKernel};

    const D: usize = 256;
    const CELLS: usize = 256;
    const SUB: usize = 8;
    type Book = [[f32; SUB]; 16];

    // Store a tile of IDs next to 32 packed bytes per subspace pair.
    // Each line of codes supplies two lookup tables to one batch of 32 rows.
    #[repr(align(64))]
    #[derive(Clone)]
    struct Tile {
        ids: [u32; 32],
        codes: [[u8; 32]; 16],
    }

    pub(super) struct Index {
        rows: usize,
        centers: Vec<[f32; D]>,
        books: Vec<Book>,
        lists: Vec<Vec<Tile>>,
    }

    #[inline]
    fn nearest<const N: usize>(x: &[f32; N], centers: &[[f32; N]]) -> usize {
        let mut best = (f32::INFINITY, 0);
        for (i, c) in centers.iter().enumerate() {
            let mut s = [0.0; 8];
            for j in 0..N {
                let d = x[j] - c[j];
                s[j % 8] += d * d;
            }
            let distance = s.iter().sum::<f32>();
            if distance < best.0 {
                best = (distance, i);
            }
        }
        best.1
    }

    fn train<const N: usize>(xs: &[[f32; N]], count: usize) -> Vec<[f32; N]> {
        let mut centers: Vec<_> = (0..count).map(|i| xs[i * xs.len() / count]).collect();
        for _ in 0..4 {
            let groups: Vec<_> = xs.par_iter().map(|x| nearest(x, &centers)).collect();
            let mut sums = vec![[0.0; N]; count];
            let mut counts = vec![0; count];
            for (x, group) in xs.iter().zip(groups) {
                counts[group] += 1;
                for (s, v) in sums[group].iter_mut().zip(x) {
                    *s += *v;
                }
            }
            for (i, center) in centers.iter_mut().enumerate() {
                if counts[i] > 0 {
                    for j in 0..N {
                        center[j] = sums[i][j] / counts[i] as f32;
                    }
                }
            }
        }
        centers
    }

    impl Index {
        fn build(data: &Quant8, rows: usize) -> Self {
            let sample: Vec<[f32; D]> = (0..8192)
                .map(|i| {
                    let row = data.row((i * rows + rows / 2) / 8192, D);
                    std::array::from_fn(|j| row[j] as f32 * data.scale[j] / 127.0)
                })
                .collect();
            let centers = train(&sample, CELLS);
            // Assign by squared distance in centered space. Quantize the
            // center weights just once, using the existing INT8 backend.
            let kernel = Int8::detect();
            let routing: Vec<_> = centers.iter().map(|c| (data.prep(c), dot_f32(c, c))).collect();
            let assign = |row: &[i8]| {
                let mut best = (f32::NEG_INFINITY, 0);
                for (i, (p, norm)) in routing.iter().enumerate() {
                    let s = 2.0 * p.factor * kernel.dot(&p.w, row) as f32 - norm;
                    if s > best.0 {
                        best = (s, i);
                    }
                }
                best.1
            };
            let mut residuals = sample;
            residuals.par_iter_mut().for_each(|x| {
                let center = &centers[nearest(x, &centers)];
                for j in 0..D {
                    x[j] -= center[j];
                }
            });
            let books: Vec<Book> = (0..32)
                .into_par_iter()
                .map(|s| {
                    let xs: Vec<[f32; SUB]> = residuals
                        .iter()
                        .map(|x| std::array::from_fn(|j| x[s * SUB + j]))
                        .collect();
                    train(&xs, 16).try_into().unwrap()
                })
                .collect();

            let mut lists: Vec<Vec<Tile>> = (0..CELLS).map(|_| Vec::new()).collect();
            let mut sizes = [0usize; CELLS];
            // Bounded temporary memory. Gather in row order for deterministic ties.
            for start in (0..rows).step_by(8192) {
                let end = (start + 8192).min(rows);
                let batch: Vec<_> = (start..end)
                    .into_par_iter()
                    .map(|r| {
                        let row = data.row(r, D);
                        let cell = assign(row);
                        let mut code = [0u8; 16];
                        for (s, book) in books.iter().enumerate() {
                            let x = std::array::from_fn(|j| {
                                let i = s * SUB + j;
                                row[i] as f32 * data.scale[i] / 127.0 - centers[cell][i]
                            });
                            code[s / 2] |= (nearest(&x, book) as u8) << ((s % 2) * 4);
                        }
                        (cell, code)
                    })
                    .collect();
                for (offset, (cell, code)) in batch.into_iter().enumerate() {
                    let lane = sizes[cell] % 32;
                    if lane == 0 {
                        lists[cell].push(Tile {
                            ids: [u32::MAX; 32],
                            codes: [[0; 32]; 16],
                        });
                    }
                    let tile = lists[cell].last_mut().unwrap();
                    tile.ids[lane] = (start + offset) as u32;
                    for (dst, c) in tile.codes.iter_mut().zip(code) {
                        dst[lane] = c;
                    }
                    sizes[cell] += 1;
                }
            }
            for list in &mut lists {
                list.shrink_to_fit();
            }
            Self {
                rows,
                centers,
                books,
                lists,
            }
        }

        fn bytes(&self) -> usize {
            use std::mem::size_of;
            self.centers.capacity() * size_of::<[f32; D]>()
                + self.books.capacity() * size_of::<Book>()
                + self.lists.capacity() * size_of::<Vec<Tile>>()
                + self
                    .lists
                    .iter()
                    .map(|l| l.capacity() * size_of::<Tile>())
                    .sum::<usize>()
        }

        fn search<K: ProductKernel>(&self, data: &Quant8, q: &[f32], k: usize, mask: &Bits) -> Option<Scan> {
            let mut cells: Vec<_> = self
                .centers
                .iter()
                .enumerate()
                .filter(|(i, _)| !self.lists[*i].is_empty())
                .map(|(i, c)| (dot_f32(q, c), i))
                .collect();
            if cells.len() < 16 {
                return None;
            }
            cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let spread = cells[0].0 - cells[cells.len() / 2].0;
            if !spread.is_finite() || spread <= 1e-8 {
                return None;
            }
            let probes = cells
                .iter()
                .take(12)
                .take_while(|c| cells[0].0 - c.0 < spread * 0.30)
                .count()
                .max(4);
            let mut lut = [[0f32; 16]; 32];
            let mut width = 1e-12f32;
            for (s, book) in self.books.iter().enumerate() {
                let mut low = f32::INFINITY;
                for (i, c) in book.iter().enumerate() {
                    lut[s][i] = dot_f32(&q[s * SUB..(s + 1) * SUB], c);
                    low = low.min(lut[s][i]);
                }
                for v in &mut lut[s] {
                    *v -= low;
                    width = width.max(*v);
                }
            }
            // Every row shares the same subtracted minima and scale.
            let scale = 255.0 / width;
            let table = lut.map(|part| part.map(|v| (v * scale).round() as u8));
            let per_cell = (k * 6).div_ceil(probes).max(64);
            let groups: Vec<_> = cells[..probes]
                .par_iter()
                .map(|&(_, i)| {
                    let mut hits = Vec::with_capacity(self.lists[i].len() * 32);
                    for tile in &self.lists[i] {
                        let sums = K::distances(&tile.codes, &table);
                        for (&row, score) in tile.ids.iter().zip(sums) {
                            if row != u32::MAX && !mask.get(row as usize) {
                                hits.push((score, row));
                            }
                        }
                    }
                    if hits.len() > per_cell {
                        hits.select_nth_unstable_by(per_cell, |a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                        hits.truncate(per_cell);
                    }
                    hits.into_iter()
                        .map(|(_, row)| (row, data.dot_decoded(q, row as usize, D)))
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut top = TopK::new(k);
            let mut scored = 0;
            for (row, score) in groups.into_iter().flatten() {
                top.push(score, row);
                scored += 1;
            }
            for row in self.rows..data.codes.len() / D {
                if !mask.get(row) {
                    top.push(data.dot_decoded(q, row, D), row as u32);
                    scored += 1;
                }
            }
            if scored < k {
                return None;
            }
            // Estimate the vault distribution independently of the selected
            // lists. A selective mask with too few samples needs a full scan.
            let mut sum = 0.0f64;
            let mut sq = 0.0f64;
            let mut n = 0;
            let kernel = Int8::detect();
            let prepared = data.prep(q);
            for i in 0..512 {
                let row = (i * self.rows + self.rows / 2) / 512;
                if mask.get(row) {
                    continue;
                }
                let s = (prepared.base + prepared.factor * kernel.dot(&prepared.w, data.row(row, D)) as f32) as f64;
                sum += s;
                sq += s * s;
                n += 1;
            }
            if n < 128 {
                return None;
            }
            let mean = sum / n as f64;
            Some(Scan {
                top: top.into_sorted(),
                mean: mean as f32,
                std: (sq / n as f64 - mean * mean).max(0.0).sqrt() as f32,
                live: mask.len() - mask.count_ones(),
            })
        }
    }

    impl VecIndex {
        pub(crate) fn ivf_ready(&self) -> bool {
            self.ivf.get().is_some()
        }

        fn coarse(&self) -> Option<(&Quant8, &Index)> {
            let Store::Q8(data) = &self.store else { return None };
            if self.dim != D || self.rows < 32768 || self.rows >= u32::MAX as usize {
                return None;
            }
            Some((data, self.ivf.get_or_init(|| Index::build(data, self.rows))))
        }

        /// Build the optional derived index before serving traffic. Returns
        /// allocated payload bytes or zero for unsupported collections.
        pub fn prepare_ivf(&self) -> usize {
            self.coarse().map_or(0, |(_, index)| index.bytes())
        }

        /// Approximate retrieval with decoded INT8 reranking. Unsupported,
        /// small and heavily filtered queries fall back to the full scan.
        pub fn scan_ivf(&self, q: &[f32], k: usize, mask: &Bits) -> Scan {
            self.scan_seeded(q, k, mask, &[])
        }

        /// Supplement IVF-PQ with an INT8 scan over one caller-selected row range.
        /// This is a ranking hint, never a permission boundary. Both routes use mask.
        pub fn scan_ivf_priority(&self, q: &[f32], k: usize, mask: &Bits, priority: std::ops::Range<usize>) -> Scan {
            assert_eq!(mask.len(), self.rows);
            assert_eq!(q.len(), self.dim);
            if (1..=256).contains(&k) && !priority.is_empty() {
                if let Some((data, _)) = self.coarse() {
                    let prepared = data.prep(q);
                    let kernel = Int8::detect();
                    let mut seeds = TopK::new(k);
                    for row in priority.start..priority.end.min(self.rows) {
                        if !mask.get(row) {
                            let dot = kernel.dot(&prepared.w, data.row(row, D));
                            seeds.push(prepared.base + prepared.factor * dot as f32, row as u32);
                        }
                    }
                    return self.scan_seeded(q, k, mask, &seeds.into_sorted());
                }
            }
            self.scan_ivf(q, k, mask)
        }

        pub(crate) fn scan_seeded(&self, q: &[f32], k: usize, mask: &Bits, seeds: &[(u32, f32)]) -> Scan {
            if (1..=256).contains(&k) && q.len() == D && mask.len() == self.rows {
                if let Some((data, index)) = self.coarse() {
                    if let Some(mut s) = index.search::<NativeProduct>(data, q, k, mask) {
                        // A strong lexical candidate can land outside the probed lists.
                        // Include its exact cosine in vector rank as well as lexical rank.
                        if !seeds.is_empty() {
                            for &(row, _) in seeds {
                                if !mask.get(row as usize) {
                                    s.top.push((row, data.dot_decoded(q, row as usize, D)));
                                }
                            }
                            s.top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                            s.top.dedup_by_key(|r| r.0);
                            s.top.truncate(k);
                        }
                        return s;
                    }
                }
            }
            self.scan(q, k, mask)
        }

        pub(super) fn invalidate_delta(&mut self) {
            if self.ivf.get().is_some_and(|index| self.rows - index.rows >= 4096) {
                self.ivf.take();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};


    #[test]
    #[cfg(feature = "ivf-pq")]
    fn ivf_mask_append_forget_and_fallback() {
        let mut v = VecIndex::new(256, 4096);
        let mut mask = Bits::default();
        let mut seed = 13u32;
        let mut next = || {
            let mut x = [0f32; 256];
            for val in &mut x {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *val = seed as i32 as f32;
            }
            crate::embed::l2_normalize(&mut x);
            x
        };
        for _ in 0..32768 {
            v.push(&next());
            mask.push(false);
        }
        let bytes = v.prepare_ivf();
        assert!(bytes > 0 && bytes < 2_000_000);
        let query = next();
        let id = v.push(&query);
        mask.push(false);
        let found = v.scan_seeded(&query, 16, &mask, &[(id, 1.0)]);
        assert_eq!(found.live, 32769);
        assert_eq!(found.top[0].0, id);
        assert_eq!(found.top.len(), 16);
        assert_eq!(
            found
                .top
                .iter()
                .map(|x| x.0)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            16
        );
        for &(row, score) in &found.top {
            assert_eq!(score, v.score_row(&query, row as usize));
            mask.set(row as usize);
        }
        let priority = v.scan_ivf_priority(&query, 16, &mask, 0..usize::MAX);
        assert_eq!(priority.top.len(), 16);
        assert!(priority.top.iter().all(|(r, _)| !mask.get(*r as usize)));
        assert_eq!(v.scan_ivf_priority(&query, 16, &mask, 0..0).top, v.scan_ivf(&query, 16, &mask).top);
        let filtered = v.scan_seeded(&query, 16, &mask, &[(id, 1.0)]);
        assert!(filtered.top.iter().all(|(r, _)| !mask.get(*r as usize)));
        assert_eq!(filtered.live, 32769 - 16);
        for row in 0..32760 {
            mask.set(row);
        }
        assert_eq!(v.scan_ivf(&query, 16, &mask).top, v.scan(&query, 16, &mask).top);
        v.zero_row(id as usize);
        assert!(v.ivf.get().is_none());
        let small = VecIndex::new(64, 1000);
        assert_eq!(small.prepare_ivf(), 0);
        assert!(small.scan_ivf(&[0.0; 64], 1, &Bits::default()).top.is_empty());
    }

    fn random_unit(rng: &mut impl Rng, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        crate::embed::l2_normalize(&mut v);
        v
    }

    #[test]
    fn scan_finds_exact_match_f32_and_int8() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let dim = 64;
        let rows: Vec<Vec<f32>> = (0..3000).map(|_| random_unit(&mut rng, dim)).collect();
        for threshold in [usize::MAX, 1000] {
            let mut idx = VecIndex::new(dim, threshold);
            let mut mask = Bits::default();
            for r in &rows {
                idx.push(r);
                mask.push(false);
            }
            assert_eq!(idx.is_int8(), threshold == 1000);
            let s = idx.scan(&rows[1234], 5, &mask);
            assert_eq!(s.top[0].0, 1234);
            assert!(s.top[0].1 > 0.95);
            assert_eq!(s.live, 3000);
            mask.set(1234);
            let s = idx.scan(&rows[1234], 5, &mask);
            assert!(s.top.iter().all(|(r, _)| *r != 1234));
        }
    }

    #[test]
    fn centered_scan_suppresses_anisotropic_background_cone() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(19);
        let dim = 64;
        // Strong shared background direction (e.g. repeated speaker names / house style).
        let mut bg = vec![0.0f32; dim];
        bg[0] = 1.0;
        let mut idx = VecIndex::new(dim, usize::MAX);
        let mut mask = Bits::default();
        let mut signal = vec![0.0f32; dim];
        signal[1] = 1.0;

        // 200 distractor rows heavily aligned with `bg` plus random noise.
        for i in 0..200 {
            let noise = random_unit(&mut rng, dim);
            let mut v: Vec<f32> = (0..dim).map(|j| 2.5 * bg[j] + (if i == 77 { 0.8 * signal[j] } else { 0.4 * noise[j] })).collect();
            crate::embed::l2_normalize(&mut v);
            idx.push(&v);
            mask.push(false);
        }
        // Query also carries heavy `bg` chatter plus a weak `signal` cue.
        let mut q: Vec<f32> = (0..dim).map(|j| 2.0 * bg[j] + 0.5 * signal[j]).collect();
        crate::embed::l2_normalize(&mut q);

        let centered = idx.scan_centered(&q, 5, &mask);
        assert_eq!(centered.top[0].0, 77, "centered scan recovers the true signal row out of the shared cone");
    }

    #[test]
    fn mmap_slab_roundtrip_matches_owned_bit_exact_and_handles_tail_zero_and_corruption() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let dim = 64;
        let rows: Vec<Vec<f32>> = (0..600).map(|_| random_unit(&mut rng, dim)).collect();
        let mut idx = VecIndex::new(dim, 200);
        let mut mask = Bits::default();
        for r in &rows {
            idx.push(r);
            mask.push(false);
        }
        assert!(idx.is_int8());
        // Force IVF build on this small fixture to test both Q8 and IVF zero-copy mapping.
        if let Store::Q8(ref mut q) = idx.store {
            q.ivf = Some(IvfQ8::build(q, dim, idx.rows));
        }

        let dir = tempfile::tempdir().unwrap();
        let slab_path = dir.path().join("vecs-test.slab");
        let fp = 0x1234_5678_9abc_def0u64;
        assert!(idx.save_slab(&slab_path, fp).unwrap());

        // Mismatched fingerprint returns None cleanly.
        assert!(VecIndex::load_mmap_slab(&slab_path, fp ^ 1, 200).unwrap().is_none());

        // Valid fingerprint opens zero-copy via mmap and matches bit-exact.
        let mut mapped = VecIndex::load_mmap_slab(&slab_path, fp, 200).unwrap().expect("mapped slab");
        assert!(mapped.is_mapped());
        assert_eq!(mapped.len(), idx.len());
        assert_eq!(mapped.mapped_bytes(), 600 * dim * 2); // Q8 codes + IVF codes both mapped
        for probe in [0usize, 17, 299, 599] {
            assert_eq!(mapped.row_f32(probe), idx.row_f32(probe));
            let s_own = idx.scan(&rows[probe], 5, &mask);
            let s_map = mapped.scan(&rows[probe], 5, &mask);
            assert_eq!(s_map.top[0].0, probe as u32);
            assert_eq!(s_map.top, s_own.top);
        }

        // Appending after mmap writes to tail without remapping, and zero_row works cleanly.
        let extra = random_unit(&mut rng, dim);
        let extra_row = mapped.push(&extra);
        mask.push(false);
        assert_eq!(extra_row, 600);
        assert_eq!(mapped.tail_bytes(), dim);
        assert_eq!(mapped.scan(&extra, 3, &mask).top[0].0, 600);

        mapped.zero_row(17);
        assert!(mapped.row_f32(17).iter().all(|x| x.abs() < 0.05));
        drop(mapped); // Release Windows mmap handle before mutating file.

        // Truncated/corrupt slab is rejected cleanly.
        let mut raw = std::fs::read(&slab_path).unwrap();
        raw.truncate(raw.len() - 10);
        std::fs::write(&slab_path, raw).unwrap();
        assert!(VecIndex::load_mmap_slab(&slab_path, fp, 200).unwrap().is_none());
    }

    #[test]
    fn topk_keeps_highest() {
        let mut t = TopK::new(3);
        for (i, s) in [0.1, 0.9, 0.5, 0.7, 0.2].iter().enumerate() {
            t.push(*s, i as u32);
        }
        let v = t.into_sorted();
        assert_eq!(v.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3, 2]);
    }
}
