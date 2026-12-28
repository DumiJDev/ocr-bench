//! Times this language's own work, stage by stage, without the models: best of many, in ms per page.
//! See tools/own.sh.
use ocr::{crop, ctc, detect, page, worker::Worker};
use serde_json::Value;
use std::time::{Duration, Instant};

fn best(mut f: impl FnMut()) -> f64 {
    let (start, mut b, mut i) = (Instant::now(), Duration::MAX, 0);
    while i < 10 || start.elapsed() < Duration::from_millis(1500) {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed());
        i += 1;
    }
    b.as_secs_f64() * 1000.0
}

#[test]
#[ignore = "a benchmark"]
fn own() {
    let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../corpus");
    let golden: Value = serde_json::from_slice(&std::fs::read(corpus.join("golden.json")).unwrap()).unwrap();
    for name in ["006-dense.png", "007-dense.png"] {
        let png = std::fs::read(corpus.join(name)).unwrap();
        let mut k = Worker::default();
        page::decode(&mut k, &png).unwrap();
        let boxes: Vec<[f32; 5]> = golden[name]["lines"].as_array().unwrap().iter()
            .map(|l| std::array::from_fn(|i| l["box"].get(i).map_or(0.0, |v| v.as_f64().unwrap() as f32))).collect();
        let w = boxes.iter().map(crop::width).max().unwrap();
        const CLASSES: usize = 1698;
        let (steps, mut seed) = (60 * boxes.len(), 1u32);
        let ids: Vec<i64> = (0..steps).map(|t| 1 + (t % (CLASSES - 1)) as i64).collect();
        let mut logits: Vec<f32> = (0..steps * CLASSES).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 20) as f32 / 4096.0 * 12.0 - 8.0
        }).collect();
        ids.iter().enumerate().for_each(|(t, &id)| logits[t * CLASSES + id as usize] = 12.0);
        let (mut dst, mut out) = (vec![0f32; crop::HEIGHT * w], Vec::new());
        let decode = best(|| page::decode(&mut k, &png).unwrap());
        let input = best(|| { detect::input(&mut k, 1024); });
        let crops = best(|| boxes.iter().for_each(|b| crop::into(&mut k.resize, &k.gray, k.w, k.h, b, &mut dst, w)));
        let reading = best(|| { out.clear(); std::hint::black_box(ctc::greedy(&ids, &logits, CLASSES, &mut out)); });
        println!("{name}  decode {decode:6.2}  input {input:6.2}  crops {crops:6.2}  ctc {reading:6.2}");
    }
}
