//! Greedy CTC reading of one line.
use crate::simd;

const MIN_CONF: f64 = 0.5;

/// Appends the ids that are neither blank nor a repeat (none when the line is too uncertain).
/// Returns the mean probability of those steps.
pub fn greedy(ids: &[i64], logits: &[f32], classes: usize, out: &mut Vec<u32>) -> f64 {
    let start = out.len();
    let (mut before, mut sum) = (0, 0.0);
    for (&id, row) in ids.iter().zip(logits.chunks_exact(classes)) {
        if id != 0 && id != before {
            // The ids are the best classes, so row[id] is the largest.
            sum += 1.0 / simd::exp_sum(row, row[id as usize]);
            out.push(id as u32);
        }
        before = id;
    }
    let kept = out.len() - start;
    let conf = if kept > 0 { sum / kept as f64 } else { 0.0 };
    if conf < MIN_CONF {
        out.truncate(start);
    }
    conf
}
