//! The inner loops that take most of this service's own time, eight floats at a time.
use std::arch::x86_64::*;

#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
compile_error!("build with -Ctarget-cpu=x86-64-v3");

/// Adding this rounds a small float to an integer (ties to even), left in the low bits.
const MAGIC: f32 = 12_582_912.0;

/// acc[x] += the sum of rows[n][x] * weights[n] for one to four rows, or = when first.
/// Several rows in one pass: the sums are read and written once, not once per row.
pub fn add(acc: &mut [f32], rows: &[&[u8]], weights: &[f32], first: bool) {
    match *rows {
        [a] => sum(acc, [a], weights, first),
        [a, b] => sum(acc, [a, b], weights, first),
        [a, b, c] => sum(acc, [a, b, c], weights, first),
        [a, b, c, d] => sum(acc, [a, b, c, d], weights, first),
        _ => unreachable!("one to four rows"),
    }
}

#[inline(always)]
fn sum<const N: usize>(acc: &mut [f32], rows: [&[u8]; N], weights: &[f32], first: bool) {
    let weights: [f32; N] = weights.try_into().unwrap();
    assert!(rows.iter().all(|r| r.len() == acc.len()));
    for (x, v) in acc.iter_mut().enumerate() {
        let before = if first { 0.0 } else { *v };
        // SAFETY: every row is as long as acc.
        *v = (0..N).fold(before, |s, n| unsafe { *rows[n].get_unchecked(x) as f32 }.mul_add(weights[n], s));
    }
}

/// out[x] = base + round(line[x] + bias) * mul, ties to even
pub fn round(line: &[f32], bias: f32, base: f32, mul: f32, out: &mut [f32]) {
    for (o, &v) in out.iter_mut().zip(line) {
        *o = base + (v + bias + MAGIC - MAGIC) * mul;
    }
}

/// out[x] = base + mul * the pixel between a[x] and b[x], sums with 11 bits of weight, at f / 2048: OpenCV's order of shifts.
pub fn blend(a: &[i32], b: &[i32], f: i32, base: f32, mul: f32, out: &mut [f32]) {
    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
        let p = (((a >> 4) * (2048 - f)) >> 16) + (((b >> 4) * f) >> 16);
        *o = base + ((p + 2) >> 2) as f32 * mul;
    }
}

/// The sum of exp(v - max) for a row whose largest value is max; relative error under 1e-4.
pub fn exp_sum(row: &[f32], max: f32) -> f64 {
    let (blocks, rest) = row.as_chunks::<16>();
    // SAFETY: the compile-time check above makes sure of AVX and FMA; each block is 2 x 8 floats.
    let lanes: [f32; 8] = unsafe {
        let (mut sum, mut more, max) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_set1_ps(max));
        for block in blocks {
            sum = _mm256_add_ps(sum, exp8(_mm256_sub_ps(_mm256_loadu_ps(block.as_ptr()), max)));
            more = _mm256_add_ps(more, exp8(_mm256_sub_ps(_mm256_loadu_ps(block.as_ptr().add(8)), max)));
        }
        std::mem::transmute(_mm256_add_ps(sum, more))
    };
    let rest: f64 = rest.iter().map(|&v| ((v - max).max(-18.0) as f64).exp()).sum();
    lanes.iter().map(|&v| v as f64).sum::<f64>() + rest
}

/// exp(d) for d <= 0, as 2^n * 2^f with n whole and f in -0.5..0.5; never under exp(-18).
#[inline(always)]
unsafe fn exp8(d: __m256) -> __m256 {
    unsafe {
        let all = |v: f32| _mm256_set1_ps(v);
        let x = _mm256_mul_ps(_mm256_max_ps(d, all(-18.0)), all(1.442695));
        let whole = _mm256_add_ps(x, all(MAGIC));
        let f = _mm256_sub_ps(x, _mm256_sub_ps(whole, all(MAGIC)));
        let p = [0.009618129, 0.05550411, 0.2402265, 0.6931472, 1.0].iter().fold(all(0.0013333558), |p, &c| _mm256_fmadd_ps(p, f, all(c)));
        _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_castps_si256(whole), 23)))
    }
}

/// Where weight t of output pixel x is, for taps: pixels 0 and 4 of each eight side by side, then 1 and 5, and so on.
pub fn tap(x: usize, t: usize) -> usize {
    x / 8 * 32 + (x % 4 * 2 + x % 8 / 4) * 4 + t
}

/// out[x] = the sum of acc[at[x] + from + t] * weights[tap(x, t)] for four taps, added to out[x] when from > 0.
/// The number of output pixels is a multiple of eight.
pub fn taps(acc: &[f32], at: &[u32], weights: &[f32], from: usize, out: &mut [f32]) {
    let four = |i: u32| {
        let a: &[f32; 4] = acc[i as usize + from..][..4].try_into().unwrap();
        unsafe { _mm_loadu_ps(a.as_ptr()) } // SAFETY: a is four floats
    };
    let (out, at, weights) = (out.as_chunks_mut::<8>().0, at.as_chunks::<8>().0, weights.as_chunks::<32>().0);
    for ((o, i), w) in out.iter_mut().zip(at).zip(weights) {
        // SAFETY: the compile-time check above makes sure of AVX; w is 4 x 8 floats, and o is eight.
        unsafe {
            let p: [__m256; 4] = std::array::from_fn(|n| _mm256_mul_ps(_mm256_set_m128(four(i[n + 4]), four(i[n])), _mm256_loadu_ps(w.as_ptr().add(8 * n))));
            let mut v = _mm256_hadd_ps(_mm256_hadd_ps(p[0], p[1]), _mm256_hadd_ps(p[2], p[3]));
            if from > 0 {
                v = _mm256_add_ps(v, _mm256_loadu_ps(o.as_ptr()));
            }
            _mm256_storeu_ps(o.as_mut_ptr(), v);
        }
    }
}
