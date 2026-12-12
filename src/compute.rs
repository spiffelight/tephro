#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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

#[inline(always)]
fn portable(a: &[i8], b: &[i8]) -> i32 {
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

// Each signed product is at most 128² in absolute value. Bound the partial
// sums too, including a row made entirely of -128.
const MAX_I32_DIM: usize = i32::MAX as usize / (128 * 128);

#[derive(Clone, Copy)]
pub(crate) struct Int8 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    avx2: bool,
}

impl Int8 {
    pub(crate) fn name(self) -> &'static str {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if self.avx2 {
            return "avx2";
        }
        "portable"
    }

    #[inline]
    pub(crate) fn detect() -> Self {
        Self {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            avx2: std::is_x86_feature_detected!("avx2"),
        }
    }

    #[inline]
    pub(crate) fn dot(self, a: &[i8], b: &[i8]) -> i64 {
        assert_eq!(a.len(), b.len());
        if a.len() > MAX_I32_DIM {
            return a
                .chunks(MAX_I32_DIM)
                .zip(b.chunks(MAX_I32_DIM))
                .map(|(x, y)| i64::from(portable(x, y)))
                .sum();
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if self.avx2 {
            // SAFETY: the private flag is set only by runtime feature detection.
            return i64::from(unsafe { avx2(a, b) });
        }
        i64::from(portable(a, b))
    }
}

// Widen both signed inputs before multiplying. vpmaddwd sums pairs into
// i32 lanes, avoiding the saturating byte multiply-add. The caller limits
// the total absolute sum to i32::MAX and checks equal slice lengths.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut offset = 0;
    while offset + 16 <= a.len() {
        // SAFETY: both slices have at least 16 bytes left. Loads are unaligned.
        let x = _mm_loadu_si128(a.as_ptr().add(offset).cast());
        let y = _mm_loadu_si128(b.as_ptr().add(offset).cast());
        let pairs = _mm256_madd_epi16(_mm256_cvtepi8_epi16(x), _mm256_cvtepi8_epi16(y));
        acc = _mm256_add_epi32(acc, pairs);
        offset += 16;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
    lanes.iter().sum::<i32>() + portable(&a[offset..], &b[offset..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[test]
    fn signed_dot_matches_wide_oracle() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for n in (0..=65).chain([127, 256, 384, 513, 768, MAX_I32_DIM, MAX_I32_DIM + 1]) {
            let a: Vec<i8> = (0..=n).map(|_| rng.gen()).collect();
            let b: Vec<i8> = (0..=n).map(|_| rng.gen()).collect();
            let a = &a[1..];
            let b = &b[..n];
            let expected: i64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            assert_eq!(Int8::detect().dot(a, b), expected);
            if n <= MAX_I32_DIM {
                assert_eq!(i64::from(portable(a, b)), expected);
            }
            for (x, y) in [(-128, -128), (-128, 127), (0, 0)] {
                assert_eq!(
                    Int8::detect().dot(&vec![x; n], &vec![y; n]),
                    n as i64 * x as i64 * y as i64
                );
            }
        }
    }

    #[test]
    fn floats_match_wide_oracle_with_roundoff() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for n in (0..=33).chain([255, 256, 385, 768]) {
            let a: Vec<f32> = (0..=n).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let products = a[1..]
                .iter()
                .zip(&a[..n])
                .map(|(&x, &y)| f64::from(x) * f64::from(y));
            let error =
                (f64::from(dot_f32(&a[1..], &a[..n])) - products.clone().sum::<f64>()).abs();
            assert!(error <= 2e-6 * products.map(f64::abs).sum::<f64>().max(1.0));
        }
    }
}
