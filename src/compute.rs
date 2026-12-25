#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 32 <= len {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)), acc3);
        i += 32;
    }
    let s01 = _mm256_add_ps(acc0, acc1);
    let s23 = _mm256_add_ps(acc2, acc3);
    let mut s = _mm256_add_ps(s01, s23);
    while i + 8 <= len {
        s = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let v128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(v128);
    let sums = _mm_add_ps(v128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < len {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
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
#[allow(dead_code)]
const MAX_I32_DIM: usize = i32::MAX as usize / (128 * 128);

#[derive(Clone, Copy)]
pub(crate) struct Int8 {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl Int8 {
    pub(crate) fn name(self) -> &'static str {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            return "avx2";
        }
        "portable"
    }

    #[inline]
    pub(crate) fn detect() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2: std::is_x86_feature_detected!("avx2"),
        }
    }

    #[allow(dead_code)]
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
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: the private flag is set only by runtime feature detection.
            return i64::from(unsafe { avx2(a, b) });
        }
        i64::from(portable(a, b))
    }
}

#[inline]
pub(crate) fn dot_i8_fast(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { avx2(a, b) };
    }
    portable(a, b)
}

// Widen both signed inputs before multiplying. vpmaddwd sums pairs into
// i32 lanes, avoiding the saturating byte multiply-add. 2-way unrolled 32 bytes/iter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(a: &[i8], b: &[i8]) -> i32 {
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
    if offset < len {
        total += portable(&a[offset..len], &b[offset..len]);
    }
    total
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

// A backend only handles fixed-size numerical blocks. Index ownership,
// filtering and row IDs stay in Rust even with a future foreign kernel.
#[cfg(feature = "ivf-pq")]
pub(crate) trait ProductKernel {
    fn distances(block: &[[u8; 32]; 16], table: &[[u8; 16]; 32]) -> [u16; 32];
}

#[cfg(feature = "ivf-pq")]
pub(crate) struct NativeProduct;

#[cfg(feature = "ivf-pq")]
impl ProductKernel for NativeProduct {
    #[inline]
    fn distances(block: &[[u8; 32]; 16], table: &[[u8; 16]; 32]) -> [u16; 32] {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: checked at runtime and all buffers have fixed extents.
            return unsafe { pq_avx2(block, table) };
        }
        let mut sums = [0u16; 32];
        for (pair, codes) in block.iter().enumerate() {
            let lo = &table[pair * 2];
            let hi = &table[pair * 2 + 1];
            for (sum, &code) in sums.iter_mut().zip(codes) {
                *sum += u16::from(lo[(code & 15) as usize]) + u16::from(hi[(code >> 4) as usize]);
            }
        }
        sums
    }
}

// Subspace table scores fit in a byte. Widen before accumulating the
// 32 contributions, so even an all-255 table fits in a u16.
#[cfg(all(feature = "ivf-pq", feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pq_avx2(block: &[[u8; 32]; 16], table: &[[u8; 16]; 32]) -> [u16; 32] {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(15);
    let mut even = _mm256_setzero_si256();
    let mut odd = even;
    let byte = _mm256_set1_epi16(255);
    for (codes, pair) in block.iter().zip(table.chunks_exact(2)) {
        // SAFETY: exactly 32 code bytes and two 16-byte lookup tables.
        let packed = _mm256_loadu_si256(codes.as_ptr().cast());
        let a = _mm256_broadcastsi128_si256(_mm_loadu_si128(pair[0].as_ptr().cast()));
        let b = _mm256_broadcastsi128_si256(_mm_loadu_si128(pair[1].as_ptr().cast()));
        let x = _mm256_shuffle_epi8(a, _mm256_and_si256(packed, mask));
        let y = _mm256_shuffle_epi8(b, _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask));
        even = _mm256_add_epi16(
            even,
            _mm256_add_epi16(_mm256_and_si256(x, byte), _mm256_and_si256(y, byte)),
        );
        odd = _mm256_add_epi16(
            odd,
            _mm256_add_epi16(_mm256_srli_epi16::<8>(x), _mm256_srli_epi16::<8>(y)),
        );
    }
    let a = _mm256_unpacklo_epi16(even, odd);
    let b = _mm256_unpackhi_epi16(even, odd);
    let mut result = [0u16; 32];
    // SAFETY: the two stores cover disjoint 16-element halves.
    _mm256_storeu_si256(result.as_mut_ptr().cast(), _mm256_permute2x128_si256::<0x20>(a, b));
    _mm256_storeu_si256(
        result.as_mut_ptr().add(16).cast(),
        _mm256_permute2x128_si256::<0x31>(a, b),
    );
    result
}

#[cfg(all(test, feature = "ivf-pq"))]
#[test]
fn pq_backend_matches_unsigned_oracle() {
    for seed in 0..=255 {
        let codes = std::array::from_fn(|p| std::array::from_fn(|j| (j * 13 + p * 31 + seed) as u8));
        let lut = std::array::from_fn(|s| {
            std::array::from_fn(|i| {
                if seed == 255 {
                    255
                } else {
                    (i * 17 + s * 7 + seed) as u8
                }
            })
        });
        let scores = NativeProduct::distances(&codes, &lut);
        for lane in 0..32 {
            let expected: u16 = (0..32)
                .map(|s| {
                    let key = (codes[s / 2][lane] >> (4 * (s % 2))) & 15;
                    lut[s][key as usize] as u16
                })
                .sum();
            assert_eq!(scores[lane], expected);
        }
    }
}
