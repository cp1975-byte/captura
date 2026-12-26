//! Small matrix routines for the network. Signals are stored one frame after another, so a signal
//! with 16 channels is `[t0c0, t0c1, .. t0c15, t1c0, ..]`. Weights are `w[input * outputs + output]`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// y[t] += x[t] * w for every frame.
pub fn apply(ins: usize, outs: usize, w: &[f32], x: &[f32], y: &mut [f32]) {
    let n = y.len() / outs;
    assert!(w.len() == ins * outs && x.len() >= n * ins && y.len() == n * outs);
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // The lengths were checked above.
        unsafe {
            match outs {
                16 => return apply_rows::<2, 6>(ins, n, w, x, y),
                8 => return apply_rows::<1, 12>(ins, n, w, x, y),
                _ => {}
            }
        }
    }
    apply_plain(ins, outs, 0, n, w, x, y);
}

fn apply_plain(ins: usize, outs: usize, from: usize, n: usize, w: &[f32], x: &[f32], y: &mut [f32]) {
    for t in from..n {
        for i in 0..ins {
            let v = x[t * ins + i];
            for o in 0..outs {
                y[t * outs + o] += v * w[i * outs + o];
            }
        }
    }
}

/// Handles R frames at a time, each with V registers of 8 outputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_rows<const V: usize, const R: usize>(ins: usize, n: usize, w: &[f32], x: &[f32], y: &mut [f32]) {
    unsafe {
        let outs = V * 8;
        let mut t = 0;
        while t + R <= n {
            let (xp, yp) = (x.as_ptr().add(t * ins), y.as_mut_ptr().add(t * outs));
            let mut acc = [[_mm256_setzero_ps(); V]; R];
            for i in 0..ins {
                let mut row = [_mm256_setzero_ps(); V];
                for (v, r) in row.iter_mut().enumerate() {
                    *r = _mm256_loadu_ps(w.as_ptr().add(i * outs + v * 8));
                }
                for (r, a) in acc.iter_mut().enumerate() {
                    let b = _mm256_broadcast_ss(&*xp.add(r * ins + i));
                    for v in 0..V {
                        a[v] = _mm256_fmadd_ps(b, row[v], a[v]);
                    }
                }
            }
            for (r, a) in acc.iter().enumerate() {
                for (v, a) in a.iter().enumerate() {
                    let p = yp.add(r * outs + v * 8);
                    _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), *a));
                }
            }
            t += R;
        }
        apply_plain(ins, outs, t, n, w, x, y);
    }
}

/// g += sum over frames of x[t] (as a column) times d[t] (as a row): the gradient of `apply`.
pub fn outer(ins: usize, outs: usize, x: &[f32], d: &[f32], g: &mut [f32]) {
    let n = d.len() / outs;
    assert!(g.len() == ins * outs && x.len() >= n * ins && d.len() == n * outs);
    let mut from = 0;
    #[cfg(target_arch = "x86_64")]
    if fast() && (outs == 16 || outs == 8) {
        while from < ins {
            let left = ins - from;
            // The lengths were checked above.
            unsafe {
                from += match (outs, left) {
                    (16, 6..) => outer_rows::<2, 6>(ins, from, n, x, d, g),
                    (16, 4..) => outer_rows::<2, 4>(ins, from, n, x, d, g),
                    (16, _) => outer_rows::<2, 1>(ins, from, n, x, d, g),
                    (_, 8..) => outer_rows::<1, 8>(ins, from, n, x, d, g),
                    _ => outer_rows::<1, 1>(ins, from, n, x, d, g),
                }
            }
        }
    }
    for t in 0..n {
        for i in from..ins {
            let v = x[t * ins + i];
            for o in 0..outs {
                g[i * outs + o] += v * d[t * outs + o];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn outer_rows<const V: usize, const R: usize>(ins: usize, from: usize, n: usize, x: &[f32], d: &[f32], g: &mut [f32]) -> usize {
    unsafe {
        let outs = V * 8;
        let mut acc = [[_mm256_setzero_ps(); V]; R];
        for t in 0..n {
            let mut row = [_mm256_setzero_ps(); V];
            for (v, r) in row.iter_mut().enumerate() {
                *r = _mm256_loadu_ps(d.as_ptr().add(t * outs + v * 8));
            }
            let xp = x.as_ptr().add(t * ins + from);
            for (r, a) in acc.iter_mut().enumerate() {
                let b = _mm256_broadcast_ss(&*xp.add(r));
                for v in 0..V {
                    a[v] = _mm256_fmadd_ps(b, row[v], a[v]);
                }
            }
        }
        for (r, a) in acc.iter().enumerate() {
            for (v, a) in a.iter().enumerate() {
                let p = g.as_mut_ptr().add((from + r) * outs + v * 8);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), *a));
            }
        }
    }
    R
}

/// Adds `b` to every frame.
pub fn add_bias(b: &[f32], y: &mut [f32]) {
    for f in y.chunks_exact_mut(b.len()) {
        for (y, b) in f.iter_mut().zip(b) {
            *y += b;
        }
    }
}

/// The gradient of `add_bias`.
pub fn sum_frames(d: &[f32], g: &mut [f32]) {
    for f in d.chunks_exact(g.len()) {
        for (g, d) in g.iter_mut().zip(f) {
            *g += d;
        }
    }
}

pub fn add(x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    for (y, x) in y.iter_mut().zip(x) {
        *y += x;
    }
}

pub fn transpose(ins: usize, outs: usize, w: &[f32], out: &mut Vec<f32>) {
    out.clear();
    for o in 0..outs {
        out.extend((0..ins).map(|i| w[i * outs + o]));
    }
}

#[inline(always)]
fn tanh1(x: f32) -> f32 {
    // Ratio of two polynomials, accurate to a few units in the last place.
    let x = x.clamp(-7.905_311, 7.905_311);
    let q = x * x;
    let p = q * -2.760_768_5e-16 + 2.000_187_9e-13;
    let p = q * p - 8.604_671_5e-11;
    let p = q * p + 5.122_297e-8;
    let p = q * p + 1.485_722_4e-5;
    let p = q * p + 6.372_619e-4;
    let p = x * (q * p + 4.893_524_6e-3);
    let d = q * 1.198_258_4e-6 + 1.185_347_1e-4;
    let d = q * d + 2.268_434_6e-3;
    let d = q * d + 4.893_525e-3;
    p / d
}

pub fn tanh(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if fast() {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &mut [f32]) {
            x.iter_mut().for_each(|v| *v = tanh1(*v));
        }
        return unsafe { wide(x) };
    }
    x.iter_mut().for_each(|v| *v = tanh1(*v));
}

/// d *= 1 - a*a, the slope of tanh where `a` is its result.
pub fn tanh_slope(a: &[f32], d: &mut [f32]) {
    for (d, a) in d.iter_mut().zip(a) {
        *d *= 1.0 - a * a;
    }
}

/// A small, repeatable random number generator (xorshift64*).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// From 0 up to 1.
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize * n) >> 32
    }
    pub fn gauss(&mut self) -> f32 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f32::consts::TAU * self.unit()).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_matches() {
        for i in -4000..4000 {
            let x = i as f32 * 0.003;
            assert!((tanh1(x) - x.tanh()).abs() < 5e-7, "{x}");
        }
    }

    #[test]
    fn matrices_match_plain_loops() {
        let mut r = Rng::new(3);
        for (ins, outs) in [(16, 16), (8, 8), (16, 8), (8, 16), (1, 16), (1, 8), (8, 1)] {
            let n = 101;
            let w: Vec<f32> = (0..ins * outs).map(|_| r.gauss()).collect();
            let x: Vec<f32> = (0..ins * n).map(|_| r.gauss()).collect();
            let (mut a, mut b) = (vec![0.5; n * outs], vec![0.5; n * outs]);
            apply(ins, outs, &w, &x, &mut a);
            apply_plain(ins, outs, 0, n, &w, &x, &mut b);
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4));
            let mut g = vec![0.0; ins * outs];
            outer(ins, outs, &x, &a, &mut g);
            for i in 0..ins {
                for o in 0..outs {
                    let s: f32 = (0..n).map(|t| x[t * ins + i] * a[t * outs + o]).sum();
                    assert!((s - g[i * outs + o]).abs() < 2e-2, "{ins} {outs} {s} {}", g[i * outs + o]);
                }
            }
        }
    }
}
