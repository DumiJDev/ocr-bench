//! Everything one worker thread reuses from page to page.
use crate::{detect::Box5, detect::Runs, resize::Scratch};

/// A growable float buffer on 64-byte lines, for tensors.
#[derive(Default)]
pub struct Floats {
    lines: Vec<Line>,
}

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[allow(dead_code, reason = "read through Floats, as floats")] [f32; 16]);

impl Floats {
    pub fn get(&self) -> &[f32] {
        // SAFETY: Line is 16 floats without padding.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.lines.len() * 16) }
    }

    /// The first n floats, with whatever they held.
    pub fn first(&mut self, n: usize) -> &mut [f32] {
        if self.lines.len() < n.div_ceil(16) {
            self.lines.resize(n.div_ceil(16), Line([0.0; 16]));
        }
        // SAFETY: as above.
        let all = unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.lines.len() * 16) };
        &mut all[..n]
    }
}

#[derive(Default)]
pub struct Worker {
    pub gray: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub resize: Scratch,
    pub tensor: Floats,
    pub runs: Runs,
    pub boxes: Vec<Box5>,
    pub heights: Vec<f32>,
    pub crop_widths: Vec<usize>,
    pub widths: Vec<i64>,
    pub by_width: Vec<usize>,
    pub batch_end: Vec<usize>,
    pub ids: Vec<u32>,
    pub lines: Vec<LineText>,
}

/// Where a line's ids are in Worker::ids, and how sure the reading is.
#[derive(Clone, Default)]
pub struct LineText {
    pub ids: std::ops::Range<usize>,
    pub conf: f64,
}
