use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use rayon::prelude::*;

/// A growable bitmap, used for tombstones and per-query exclusion masks.
#[derive(Clone, Debug, Default)]
pub struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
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

/// int8 codes with per-dimension scales, centred on the corpus mean.
/// x_j ≈ mean_j + scale_j * code_j / 127.
struct Quant8 {
    mean: Vec<f32>,
    scale: Vec<f32>,
    codes: Vec<i8>,
}

enum Store {
    F32(Vec<f32>),
    Q8(Quant8),
}

/// Packed row-major vectors with an exact scan. Rows stay f32 until `int8_threshold`
/// rows, then switch to int8 (4x smaller; bandwidth-bound scan at 100k+).
pub struct VecIndex {
    dim: usize,
    rows: usize,
    store: Store,
    int8_threshold: usize,
    /// Running sum and count of live rows, for `mean` and anisotropic query centering.
    sum: Vec<f64>,
    live: usize,
}

const BLOCK: usize = 4096;
const PARALLEL_ROWS: usize = 16_384;

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Eight independent accumulators so LLVM can vectorize without reassociating floats.
    let mut acc = [0.0f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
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

struct QueryQ8 {
    base: f32,
    factor: f32,
    w: Vec<i8>,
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
        let mut q = Quant8 { mean, scale, codes: Vec::with_capacity(data.len()) };
        for r in data.chunks_exact(dim) {
            q.push(r);
        }
        q
    }

    fn push(&mut self, v: &[f32]) {
        for j in 0..v.len() {
            let c = ((v[j] - self.mean[j]) / self.scale[j]).clamp(-1.0, 1.0) * 127.0;
            self.codes.push(c.round() as i8);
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

    fn row(&self, row: usize, dim: usize) -> &[i8] {
        &self.codes[row * dim..(row + 1) * dim]
    }

    /// q · decode(row), without allocating: q·mean + Σ q_j·scale_j·code_j / 127.
    fn dot_decoded(&self, q: &[f32], row: usize, dim: usize) -> f32 {
        let codes = self.row(row, dim);
        let mut s = 0.0f32;
        for j in 0..dim {
            s += q[j] * (self.mean[j] + self.scale[j] * codes[j] as f32 / 127.0);
        }
        s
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
        Self { dim, rows: 0, store: Store::F32(Vec::new()), int8_threshold, sum: vec![0.0; dim], live: 0 }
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
        if self.rows == self.int8_threshold {
            self.quantize();
        }
        (self.rows - 1) as u32
    }

    /// Switch to int8 now (normally automatic at the threshold).
    pub fn quantize(&mut self) {
        if let Store::F32(d) = &self.store {
            let q = Quant8::build(d, self.dim);
            self.store = Store::Q8(q);
        }
    }

    /// Overwrite a row with zeros (used by `forget`, together with the tombstone bit).
    pub fn zero_row(&mut self, row: usize) {
        let dim = self.dim;
        let old = self.row_f32(row);
        if old.iter().any(|x| *x != 0.0) {
            self.sum.iter_mut().zip(&old).for_each(|(s, x)| *s -= *x as f64);
            self.live = self.live.saturating_sub(1);
        }
        match &mut self.store {
            Store::F32(d) => d[row * dim..(row + 1) * dim].iter_mut().for_each(|x| *x = 0.0),
            Store::Q8(q) => {
                for j in 0..dim {
                    q.codes[row * dim + j] = ((-q.mean[j] / q.scale[j]).clamp(-1.0, 1.0) * 127.0).round() as i8;
                }
            }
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

    /// Exact scan over all rows not set in `mask`.
    pub fn scan(&self, q: &[f32], k: usize, mask: &Bits) -> Scan {
        match &self.store {
            Store::F32(d) => {
                let dim = self.dim;
                self.scan_with(|r| dot_f32(q, &d[r * dim..(r + 1) * dim]), k, mask)
            }
            Store::Q8(qz) => {
                let p = qz.prep(q);
                let dim = self.dim;
                let mut s = self.scan_with(|r| p.base + p.factor * dot_i8(&p.w, qz.row(r, dim)) as f32, k, mask);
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
        let Some(mu) = self.effective_mean() else { return self.scan(q, k, mask) };
        if q.iter().all(|x| *x == 0.0) {
            return self.scan(q, k, mask);
        }
        let mut cq: Vec<f32> = q.iter().zip(&mu).map(|(a, m)| a - m).collect();
        crate::embed::l2_normalize(&mut cq);
        let mut s = self.scan(&cq, k, mask);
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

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
    fn topk_keeps_highest() {
        let mut t = TopK::new(3);
        for (i, s) in [0.1, 0.9, 0.5, 0.7, 0.2].iter().enumerate() {
            t.push(*s, i as u32);
        }
        let v = t.into_sorted();
        assert_eq!(v.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3, 2]);
    }
}
