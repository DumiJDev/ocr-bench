//! Recognizer inputs: each line with the page above and below it, 96 pixels high.
use crate::{detect::Box5, resize, resize::Scratch, resize::Window};

pub const HEIGHT: usize = 96;
pub const WIDTH_MULTIPLE: usize = 8;
pub const MIN_BATCH_WIDTH: usize = 32;
const MAX_WIDTH: usize = 4096;
const PAD_X: f64 = 0.3;
const PAD_Y: f64 = (3.0 * (1.0 + 2.0 * 0.2) - 1.0) / 2.0;
const MAX_BATCH: usize = 64;
const MIN_WIDTH: usize = 64;
/// Small batches: larger ones are slower on a CPU and hold more memory.
const MAX_AREA: usize = 4096;

/// The padded box in whole pixels: x0, y0, width, height.
fn place(b: &Box5) -> (i64, i64, usize, usize) {
    let [x0, y0, x1, y1] = [b[0], b[1], b[2], b[3]].map(f64::from);
    let h = (y1 - y0).max(1.0);
    let (left, top) = ((x0 - PAD_X * h).floor() as i64, (y0 - PAD_Y * h).floor() as i64);
    let (right, bottom) = ((x1 + PAD_X * h).ceil() as i64, (y1 + PAD_Y * h).ceil() as i64);
    (left, top, (right - left).max(1) as usize, (bottom - top).max(1) as usize)
}

/// Width of the line at the recognizer's scale.
pub fn width(b: &Box5) -> usize {
    let (_, _, w, h) = place(b);
    (((w * HEIGHT) as f64 / h as f64).round_ties_even() as usize).clamp(WIDTH_MULTIPLE, MAX_WIDTH)
}

/// Writes the ink map of one line to dst, rows `stride` apart.
pub fn into(k: &mut Scratch, gray: &[u8], img_w: usize, img_h: usize, b: &Box5, dst: &mut [f32], stride: usize) {
    let (x0, y0, w, h) = place(b);
    let dark = is_dark(gray, img_w, img_h, b);
    let (pad, base, mul) = if dark { (0, 0.0, 1.0 / 255.0) } else { (255, 1.0, -1.0 / 255.0) };
    let nw = width(b);
    resize::run(k, &Window::part(gray, img_w, img_h, x0, y0, w, h, pad), nw, HEIGHT, h > HEIGHT, base, mul, dst, stride);
    resize::blank(dst, nw, HEIGHT, stride);
}

/// Light text on a dark ground: the bright tail of the box's histogram is the longer one.
pub fn is_dark(gray: &[u8], w: usize, h: usize, b: &Box5) -> bool {
    let (x0, y0) = (b[0].max(0.0) as usize, b[1].max(0.0) as usize);
    let (x1, y1) = (w.min(b[2] as usize + 1), h.min(b[3] as usize + 1));
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    // Four tables: on plain paper one counter would wait for itself at every pixel.
    let mut tables = [[0u32; 256]; 4];
    for row in gray.chunks_exact(w).take(y1).skip(y0) {
        let (blocks, rest) = row[x0..x1].as_chunks::<4>();
        for block in blocks {
            for (table, &p) in tables.iter_mut().zip(block) {
                table[p as usize] += 1;
            }
        }
        for &p in rest {
            tables[0][p as usize] += 1;
        }
    }
    let hist = std::array::from_fn(|v| tables.iter().map(|t| t[v]).sum());
    let n = (x1 - x0) * (y1 - y0);
    let [lo, mid, hi] = [0.02, 0.5, 0.98].map(|q| percentile(&hist, n, q));
    hi - mid > 2.0 * (mid - lo) + 8.0
}

fn percentile(hist: &[u32; 256], n: usize, q: f64) -> f64 {
    // The i-th smallest pixel.
    let value = |i: usize| {
        let mut seen = 0;
        hist.iter().position(|&c| { seen += c as usize; seen > i }).unwrap_or(255) as f64
    };
    let x = q * (n - 1) as f64;
    let i = x as usize;
    let lo = value(i);
    lo + (value((i + 1).min(n - 1)) - lo) * (x - i as f64)
}

/// Groups lines of similar width: `lines` holds line numbers, and batch b ends at ends[b].
pub fn batches(widths: &[usize], lines: &mut Vec<usize>, ends: &mut Vec<usize>) {
    lines.clear();
    lines.extend(0..widths.len());
    lines.sort_unstable_by_key(|&i| (widths[i], i));
    ends.clear();
    let (mut from, mut first) = (0, 0);
    for (i, &line) in lines.iter().enumerate() {
        let w = widths[line].max(MIN_WIDTH);
        let size = i - from;
        if size > 0 && (size >= MAX_BATCH || w as f64 > 1.3 * first as f64 || (size + 1) * w > MAX_AREA) {
            ends.push(i);
            from = i;
        }
        if i == from {
            first = w;
        }
    }
    if from < lines.len() {
        ends.push(lines.len());
    }
}
