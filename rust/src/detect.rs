//! The line detector's input and output.
use crate::{resize, resize::Window, worker::Worker};

const STRIDE: usize = 2;
const MULTIPLE: usize = 32;
const MIN_AREA: u32 = 2;
const X_SHRINK: f64 = 0.15;

/// x0, y0, x1, y1, score
pub type Box5 = [f32; 5];

/// The page as an ink map in k.tensor, its long side at `long`. Returns its height, width and scale.
pub fn input(k: &mut Worker, long: usize) -> (usize, usize, f64) {
    let scale = long as f64 / k.w.max(k.h) as f64;
    let side = |v: usize| ((v as f64 * scale).round_ties_even() as usize).max(1);
    let (nh, nw) = (side(k.h), side(k.w));
    let (h, w) = (nh.next_multiple_of(MULTIPLE), nw.next_multiple_of(MULTIPLE));
    let dst = k.tensor.first(h * w);
    resize::run(&mut k.resize, &Window::page(&k.gray, k.w, k.h), nw, nh, scale < 1.0, 1.0, -1.0 / 255.0, dst, w);
    resize::blank(dst, nw, nh, w);
    (h, w, scale)
}

/// One horizontal run of text pixels; the first run of a component collects the others.
#[derive(Clone, Copy)]
struct Run {
    from: usize,
    to: usize,
    left: usize,
    right: usize,
    area: u32,
    top: f64,
    bottom: f64,
    prob: f64,
}

#[derive(Default)]
pub struct Runs {
    runs: Vec<Run>,
    parent: Vec<u32>,
}

/// Boxes from out[3, h, w]: text logit, distance to the top, distance to the bottom. Components are
/// built from horizontal runs, so their order is that of their first pixel.
pub fn decode(k: &mut Runs, boxes: &mut Vec<Box5>, out: &[f32], h: usize, w: usize) {
    let (logits, rest) = out.split_at(h * w);
    let (tops, bottoms) = rest.split_at(h * w);
    let Runs { runs, parent } = k;
    runs.clear();
    parent.clear();
    let mut above = 0..0;
    for y in 0..h {
        let start = runs.len();
        let py = (y as f32 + 0.5) * STRIDE as f32;
        let at = y * w..(y + 1) * w;
        let (logit, top, bottom) = (&logits[at.clone()], &tops[at.clone()], &bottoms[at]);
        let mut x = 0;
        while x < w {
            if !(logit[x] > 0.0) {
                x += 1;
                continue;
            }
            let from = x;
            let (mut t, mut b, mut p) = (0f64, 0f64, 0f64);
            while x < w && logit[x] > 0.0 {
                t += (py - top[x]) as f64;
                b += (py + bottom[x]) as f64;
                p += 1.0 / (1.0 + (-logit[x] as f64).exp());
                x += 1;
            }
            let id = runs.len() as u32;
            runs.push(Run { from, to: x, left: from, right: x, area: (x - from) as u32, top: t, bottom: b, prob: p });
            parent.push(id);
            while !above.is_empty() && runs[above.start].to <= from {
                above.start += 1;
            }
            for a in above.clone() {
                if runs[a].from >= x {
                    break;
                }
                let (i, j) = (root(parent, a as u32), root(parent, id));
                parent[i.max(j) as usize] = i.min(j);
            }
        }
        above = start..runs.len();
    }
    // A root has the lowest index of its component: it comes before the runs added to it.
    for r in 0..runs.len() {
        let p = root(parent, r as u32) as usize;
        if p != r {
            let run = runs[r];
            let all = &mut runs[p];
            all.area += run.area;
            all.left = all.left.min(run.left);
            all.right = all.right.max(run.right);
            all.top += run.top;
            all.bottom += run.bottom;
            all.prob += run.prob;
        }
    }
    boxes.clear();
    for (i, r) in runs.iter().enumerate() {
        if parent[i] as usize != i || r.area < MIN_AREA {
            continue;
        }
        let n = r.area as f64;
        let (y0, y1) = (r.top / n, r.bottom / n);
        let ex = X_SHRINK * (y1 - y0).max(1.0);
        let x0 = (r.left * STRIDE) as f64 - ex;
        let x1 = (r.right * STRIDE) as f64 + ex;
        boxes.push([x0 as f32, y0 as f32, x1 as f32, y1 as f32, (r.prob / n) as f32]);
    }
}

fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

pub fn median_height(boxes: &[Box5], v: &mut Vec<f32>) -> f64 {
    v.clear();
    v.extend(boxes.iter().map(|b| b[3] - b[1]));
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    (if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }) as f64
}

/// From detector pixels to page pixels, inside the page.
pub fn to_page(boxes: &mut [Box5], scale: f64, w: usize, h: usize) {
    for b in boxes {
        for (j, v) in b[..4].iter_mut().enumerate() {
            *v = (*v / scale as f32).clamp(0.0, if j % 2 == 0 { w } else { h } as f32);
        }
    }
}

/// Sorts the boxes in reading order: rows from the top, each from the left.
pub fn order(boxes: &mut [Box5]) {
    let left = |a: &Box5, b: &Box5| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]));
    let middle = |b: &Box5| b[1] as f64 + b[3] as f64;
    boxes.sort_by(|a, b| middle(a).total_cmp(&middle(b)).then(left(a, b)));
    let mut rest = boxes;
    while let Some(first) = rest.first().map(|b| b.map(f64::from)) {
        let same = |b: &Box5| {
            let b = b.map(f64::from);
            first[3].min(b[3]) - first[1].max(b[1]) > 0.5 * (first[3] - first[1]).min(b[3] - b[1])
        };
        let n = 1 + rest[1..].iter().take_while(|b| same(b)).count();
        let (row, after) = rest.split_at_mut(n);
        row.sort_by(left);
        rest = after;
    }
}
