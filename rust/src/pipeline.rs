//! One page: PNG bytes in, the JSON response out.
use crate::{Error, crop, ctc, detect, ort::Ort, page, vocab::Vocab, worker::LineText, worker::Worker};
use std::time::{Duration, Instant};

const MIN_HEIGHT: f64 = 9.0;
const TARGET_HEIGHT: f64 = 12.0;
const MAX_SIDE: f64 = 2048.0;
const MIN_LINES: usize = 8;

pub struct Pipeline {
    pub vocab: Vocab,
    pub ort: Ort,
}

impl Pipeline {
    pub fn run(&self, k: &mut Worker, body: &[u8]) -> Result<Vec<u8>, Error> {
        let start = Instant::now();
        page::decode(k, body)?;
        let decode = start.elapsed();
        let (mut pre, mut infer) = (Duration::ZERO, Duration::ZERO);
        let mut side = self.vocab.long_side;
        let scale = loop {
            let t = Instant::now();
            let (h, w, scale) = detect::input(k, side);
            let t1 = Instant::now();
            let out = self.ort.det(k.tensor.get(), h, w)?;
            infer += t1.elapsed();
            pre += t1 - t;
            let (h, w, data) = out.view()?;
            detect::decode(&mut k.runs, &mut k.boxes, data, h, w);
            let finer = if side == self.vocab.long_side { finer_side(k, side) } else { 0 };
            if finer <= side {
                break scale;
            }
            side = finer;
        };
        detect::to_page(&mut k.boxes, scale, k.w, k.h);
        detect::order(&mut k.boxes);

        k.crop_widths.clear();
        k.crop_widths.extend(k.boxes.iter().map(crop::width));
        crop::batches(&k.crop_widths, &mut k.by_width, &mut k.batch_end);
        k.ids.clear();
        k.lines.clear();
        k.lines.resize(k.boxes.len(), LineText::default());
        let mut from = 0;
        for &end in &k.batch_end {
            let t = Instant::now();
            let batch = &k.by_width[std::mem::replace(&mut from, end)..end];
            let widest = k.crop_widths[batch[batch.len() - 1]].max(crop::MIN_BATCH_WIDTH);
            let w = widest.next_multiple_of(crop::WIDTH_MULTIPLE);
            let x = k.tensor.first(batch.len() * crop::HEIGHT * w);
            for (&line, dst) in batch.iter().zip(x.chunks_exact_mut(crop::HEIGHT * w)) {
                crop::into(&mut k.resize, &k.gray, k.w, k.h, &k.boxes[line], dst, w);
            }
            k.widths.clear();
            k.widths.extend(batch.iter().map(|&line| k.crop_widths[line] as i64));
            let t1 = Instant::now();
            let out = self.ort.rec(k.tensor.get(), &k.widths, w)?;
            infer += t1.elapsed();
            pre += t1 - t;
            let (steps, classes, ids, lengths, logits) = out.view()?;
            for (i, &line) in batch.iter().enumerate() {
                let n = lengths[i] as usize;
                let first = k.ids.len();
                let conf = ctc::greedy(&ids[i * steps..][..n], &logits[i * steps * classes..][..n * classes], classes, &mut k.ids);
                k.lines[line] = LineText { ids: first..k.ids.len(), conf };
            }
        }
        Ok(self.write(k, start, decode, pre, infer))
    }

    fn write(&self, k: &Worker, start: Instant, decode: Duration, pre: Duration, infer: Duration) -> Vec<u8> {
        let mut o = Vec::with_capacity(256 + k.boxes.len() * 96 + k.ids.len() * 2);
        o.extend_from_slice(b"{\"lines\":[");
        for (i, (b, l)) in k.boxes.iter().zip(&k.lines).enumerate() {
            o.extend_from_slice(if i == 0 { b"{\"text\":\"" } else { b",{\"text\":\"" });
            self.vocab.write(&mut o, &k.ids[l.ids.clone()]);
            o.extend_from_slice(b"\",\"box\":[");
            for (j, &v) in b[..4].iter().enumerate() {
                fixed(&mut o, v as f64, 3);
                o.extend_from_slice(if j < 3 { b"," } else { b"],\"score\":" });
            }
            fixed(&mut o, l.conf, 5);
            o.push(b'}');
        }
        let total = start.elapsed();
        o.extend_from_slice(b"],\"timing\":{");
        for (name, t) in [("decode", decode), ("pre", pre), ("infer", infer), ("post", total - decode - pre - infer), ("total", total)] {
            o.push(b'"');
            o.extend_from_slice(name.as_bytes());
            o.extend_from_slice(b"_us\":");
            digits(&mut o, t.as_micros() as u64, 1);
            o.push(if name == "total" { b'}' } else { b',' });
        }
        o.push(b'}');
        o
    }
}

/// The side for a second pass when the page's lines are too small for the first, else 0.
fn finer_side(k: &mut Worker, side: usize) -> usize {
    if k.boxes.len() < MIN_LINES {
        return 0;
    }
    let height = detect::median_height(&k.boxes, &mut k.heights);
    if height < MIN_HEIGHT { (side as f64 * TARGET_HEIGHT / height.max(1.0)).min(MAX_SIDE) as usize / 32 * 32 } else { 0 }
}

fn digits(o: &mut Vec<u8>, mut v: u64, min: usize) {
    let mut d = [b'0'; 20];
    let mut at = 20;
    while v > 0 {
        at -= 1;
        d[at] += (v % 10) as u8;
        v /= 10;
    }
    o.extend_from_slice(&d[at.min(20 - min)..]);
}

/// A non-negative number with a fixed count of decimals.
fn fixed(o: &mut Vec<u8>, v: f64, decimals: usize) {
    let unit = 10u64.pow(decimals as u32);
    let r = (v * unit as f64 + 0.5) as u64;
    digits(o, r / unit, 1);
    o.push(b'.');
    digits(o, r % unit, decimals);
}
