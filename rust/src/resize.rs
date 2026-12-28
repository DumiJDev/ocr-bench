//! OpenCV's INTER_AREA and INTER_LINEAR for gray images, straight into a float tensor.
use crate::simd;

/// Part of an image, or more than it: outside the image it holds `pad`.
pub struct Window<'a> {
    img: &'a [u8],
    img_w: usize,
    img_h: usize,
    pub x0: i64,
    pub y0: i64,
    pub w: usize,
    pub h: usize,
    pub pad: u8,
}

impl<'a> Window<'a> {
    pub fn page(img: &'a [u8], w: usize, h: usize) -> Self {
        Window { img, img_w: w, img_h: h, x0: 0, y0: 0, w, h, pad: 0 }
    }

    pub fn part(img: &'a [u8], img_w: usize, img_h: usize, x0: i64, y0: i64, w: usize, h: usize, pad: u8) -> Self {
        Window { img, img_w, img_h, x0, y0, w, h, pad }
    }

    /// Row y of the window: borrowed when it lies inside the image, else built in `own`.
    fn row<'b>(&'b self, y: usize, own: &'b mut Vec<u8>) -> &'b [u8] {
        let y = self.y0 + y as i64;
        if y < 0 || y >= self.img_h as i64 {
            own.clear();
            own.resize(self.w, self.pad);
            return own;
        }
        let line = &self.img[y as usize * self.img_w..][..self.img_w];
        if self.x0 >= 0 && self.x0 as usize + self.w <= self.img_w {
            return &line[self.x0 as usize..][..self.w];
        }
        let a = (-self.x0).clamp(0, self.w as i64) as usize;
        let b = (self.img_w as i64 - self.x0).clamp(a as i64, self.w as i64) as usize;
        own.clear();
        own.resize(self.w, self.pad);
        if b > a {
            own[a..b].copy_from_slice(&line[(self.x0 + a as i64) as usize..][..b - a]);
        }
        own
    }
}

#[derive(Default)]
pub struct Scratch {
    rows: [Vec<u8>; 4],
    acc: Vec<f32>,
    line: Vec<f32>,
    at: Vec<u32>,
    weights: Vec<f32>,
    places: Vec<(i32, i32)>,
    sums: [Vec<i32>; 2],
}

/// The source pixels under one output pixel: part of one, whole ones, and part of one.
struct Span {
    from: usize,
    to: usize,
    first: f32,
    mid: f32,
    last: f32,
}

impl Span {
    fn new(d: usize, scale: f64, len: usize) -> Span {
        let f1 = d as f64 * scale;
        let f2 = f1 + scale;
        let cell = scale.min(len as f64 - f1);
        let to = (f2.floor() as usize).min(len - 1);
        let from = (f1.ceil() as usize).min(to);
        let (before, after) = (from as f64 - f1, f2 - to as f64);
        Span {
            from,
            to,
            first: if before > 1e-3 { (before / cell) as f32 } else { 0.0 },
            mid: (1.0 / cell) as f32,
            last: if after > 1e-3 { (after.min(1.0).min(cell) / cell) as f32 } else { 0.0 },
        }
    }

    fn start(&self) -> usize {
        self.from - (self.first > 0.0) as usize
    }

    /// The weight of source pixel s, from start() on.
    fn weight(&self, s: usize) -> f32 {
        if s < self.from { self.first } else if s < self.to { self.mid } else if s == self.to { self.last } else { 0.0 }
    }
}

/// Resizes the window to nw x nh. Each pixel, rounded to 0..255, is written as base + pixel * mul to
/// dst[y * stride + x].
#[allow(clippy::too_many_arguments)]
pub fn run(k: &mut Scratch, win: &Window, nw: usize, nh: usize, area: bool, base: f32, mul: f32, dst: &mut [f32], stride: usize) {
    if area && win.w >= nw && win.h >= nh {
        shrink(k, win, nw, nh, base, mul, dst, stride);
    } else {
        linear(k, win, nw, nh, area, base, mul, dst, stride);
    }
}

/// Zero in all of dst but the nw x nh pixels that run writes: the tensor still holds the page before.
pub fn blank(dst: &mut [f32], nw: usize, nh: usize, stride: usize) {
    let (image, below) = dst.split_at_mut(nh * stride);
    image.chunks_exact_mut(stride).for_each(|row| row[nw..].fill(0.0));
    below.fill(0.0);
}

/// Rows first (whole source rows added with one weight), then columns once per output row.
#[allow(clippy::too_many_arguments)]
fn shrink(k: &mut Scratch, win: &Window, nw: usize, nh: usize, base: f32, mul: f32, dst: &mut [f32], stride: usize) {
    let (sx, sy) = (win.w as f64 / nw as f64, win.h as f64 / nh as f64);
    // Four taps cover the span of an output pixel up to a scale of 3; larger scales take turns of four.
    let taps = (sx.ceil() as usize + 1).next_multiple_of(4);
    // The kernel makes eight pixels at a time; those past the end get no weight.
    let wide = nw.next_multiple_of(8);
    k.at.clear();
    k.at.resize(wide, 0);
    k.weights.clear();
    k.weights.resize(wide * taps, 0.0);
    for (d, s) in (0..nw).map(|d| (d, Span::new(d, sx, win.w))) {
        k.at[d] = s.start() as u32;
        for t in 0..taps {
            k.weights[t / 4 * 4 * wide + simd::tap(d, t % 4)] = s.weight(s.start() + t);
        }
    }
    k.acc.clear();
    k.acc.resize(win.w + taps, 0.0);
    k.line.resize(wide, 0.0);
    // For exact halves OpenCV rounds ties up, not to even; sums of four pixels end in .0, .25, .5 or .75.
    let bias = if win.w == 2 * nw && win.h == 2 * nh { 0.125 } else { 0.0 };
    for (y, out) in dst.chunks_mut(stride).take(nh).enumerate() {
        let s = Span::new(y, sy, win.h);
        let (start, end) = (s.start(), s.to + (s.last > 0.0) as usize);
        for r in (start..end).step_by(4) {
            let n = (end - r).min(4);
            let (mut rows, mut weights) = ([&[][..]; 4], [0.0; 4]);
            for (i, own) in k.rows[..n].iter_mut().enumerate() {
                rows[i] = win.row(r + i, own);
                weights[i] = s.weight(r + i);
            }
            simd::add(&mut k.acc[..win.w], &rows[..n], &weights[..n], r == start);
        }
        for from in (0..taps).step_by(4) {
            simd::taps(&k.acc, &k.at, &k.weights[from * wide..], from, &mut k.line);
        }
        simd::round(&k.line[..nw], bias, base, mul, &mut out[..nw]);
    }
}

/// OpenCV's 8-bit linear rule, in the same 11-bit fixed point, so that the pixels are the same ones.
#[allow(clippy::too_many_arguments)]
fn linear(k: &mut Scratch, win: &Window, nw: usize, nh: usize, area: bool, base: f32, mul: f32, dst: &mut [f32], stride: usize) {
    let last = win.w as i32 - 1;
    k.places.clear();
    k.places.extend((0..nw).map(|d| match place(d, nw, win.w, area) {
        (s, _) if s < 0 => (0, 0),
        (s, _) if s >= last => (last, 0),
        p => p,
    }));
    // From output pixel "inner" on, the right neighbour would be outside.
    let inner = k.places.partition_point(|p| p.0 < last);
    let [a, b] = &mut k.sums;
    a.resize(nw, 0);
    b.resize(nw, 0);
    let (mut have0, mut have1) = (usize::MAX, usize::MAX);
    for (y, out) in dst.chunks_mut(stride).take(nh).enumerate() {
        let (s, f) = place(y, nh, win.h, area);
        let row = |s: i32| s.clamp(0, win.h as i32 - 1) as usize;
        let (s0, s1) = (row(s), row(s + 1));
        if have1 == s0 && have0 != s0 {
            std::mem::swap(a, b);
            (have0, have1) = (s0, usize::MAX);
        }
        if have0 != s0 {
            columns(win.row(s0, &mut k.rows[0]), &k.places, inner, a);
            have0 = s0;
        }
        if have1 != s1 {
            columns(win.row(s1, &mut k.rows[0]), &k.places, inner, b);
            have1 = s1;
        }
        simd::blend(a, b, f, base, mul, &mut out[..nw]);
    }
}

/// Source position of output pixel d, and the 11-bit weight of the pixel after it.
fn place(d: usize, out: usize, len: usize, area: bool) -> (i32, i32) {
    let inverse = out as f64 / len as f64;
    let scale = 1.0 / inverse;
    let (s, f) = if area {
        // OpenCV's rule when INTER_AREA has to enlarge an axis
        let s = (d as f64 * scale).floor();
        let f = ((d + 1) as f64 - (s + 1.0) * inverse) as f32;
        (s as i32, if f <= 0.0 { 0.0 } else { f - f.floor() })
    } else {
        let p = ((d as f64 + 0.5) * scale - 0.5) as f32;
        (p.floor() as i32, p - p.floor())
    };
    (s, (f * 2048.0).round_ties_even() as i32)
}

fn columns(row: &[u8], places: &[(i32, i32)], inner: usize, out: &mut [i32]) {
    let (near, edge) = places.split_at(inner);
    for (o, &(s, f)) in out.iter_mut().zip(near) {
        let (a, b) = (row[s as usize] as i32, row[s as usize + 1] as i32);
        *o = (a << 11) + (b - a) * f;
    }
    for (o, &(s, _)) in out[inner..].iter_mut().zip(edge) {
        *o = (row[s as usize] as i32) << 11;
    }
}
