//! The fixtures made by tools/golden.py from the reference implementation.
use ocr::{crop, ctc, detect, resize, vocab::Vocab, worker::Worker};
use serde_json::Value;
use std::path::{Path, PathBuf};

struct File {
    bytes: Vec<u8>,
    shape: Vec<usize>,
}

impl File {
    fn f32(&self) -> Vec<f32> {
        self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn i64(&self) -> Vec<i64> {
        self.bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
    }
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata")
}

fn files(v: &Value) -> Vec<File> {
    v.as_array().unwrap().iter().map(|f| File {
        bytes: std::fs::read(data().join(f["file"].as_str().unwrap())).unwrap(),
        shape: f["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect(),
    }).collect()
}

/// Runs every case of one kind on one worker, so stale scratch data would show.
fn each(op: &str, min: usize, f: impl Fn(&mut Worker, &Value, Vec<File>, Vec<File>, f64)) {
    let all: Vec<Value> = serde_json::from_slice(&std::fs::read(data().join("cases.json")).unwrap()).unwrap();
    let mut k = Worker::default();
    let mut n = 0;
    for c in all.iter().filter(|c| c["op"] == op) {
        f(&mut k, &c["params"], files(&c["in"]), files(&c["out"]), c["tol"].as_f64().unwrap());
        n += 1;
    }
    assert!(n >= min, "{n} cases of {op}");
}

fn near(want: &[f32], got: &[f32], tol: f64) {
    assert_eq!(want.len(), got.len());
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert!((*w as f64 - *g as f64).abs() <= tol, "at {i}: {g}, want {w}");
    }
}

#[test]
fn resizes() {
    each("resize", 9, |k, p, i, o, tol| {
        let (h, w, nh, nw) = (i[0].shape[0], i[0].shape[1], o[0].shape[0], o[0].shape[1]);
        let stride = nw + 3;
        let mut dst = vec![0f32; nh * stride];
        let win = resize::Window::page(&i[0].bytes, w, h);
        resize::run(&mut k.resize, &win, nw, nh, p["area"].as_bool().unwrap(), 0.0, 1.0, &mut dst, stride);
        for y in 0..nh {
            let want: Vec<f32> = o[0].bytes[y * nw..][..nw].iter().map(|&b| b as f32).collect();
            near(&want, &dst[y * stride..][..nw], tol);
            assert_eq!(dst[y * stride + nw..(y + 1) * stride], [0.0; 3]);
        }
    });
}

#[test]
fn makes_the_detector_input() {
    each("det_input", 2, |k, p, i, o, tol| {
        k.gray = i[0].bytes.clone();
        (k.h, k.w) = (i[0].shape[0], i[0].shape[1]);
        k.tensor.first(4 << 20).fill(7.0); // what the page before left
        let (h, w, scale) = detect::input(k, p["long"].as_u64().unwrap() as usize);
        assert_eq!(o[0].shape, [h, w]);
        assert!((scale - p["scale"].as_f64().unwrap()).abs() < 1e-9);
        near(&o[0].f32(), &k.tensor.get()[..h * w], tol);
    });
}

#[test]
fn decodes_detector_output() {
    each("decode", 1, |k, _, i, o, tol| {
        detect::decode(&mut k.runs, &mut k.boxes, &i[0].f32(), i[0].shape[1], i[0].shape[2]);
        assert_eq!(o[0].shape[0], k.boxes.len());
        near(&o[0].f32(), &k.boxes.concat(), tol);
    });
}

#[test]
fn crops_lines() {
    each("crop", 8, |k, p, i, o, tol| {
        k.gray = i[0].bytes.clone();
        (k.h, k.w) = (i[0].shape[0], i[0].shape[1]);
        let mut b = [0f32; 5];
        for (j, v) in p["box"].as_array().unwrap().iter().enumerate() {
            b[j] = v.as_f64().unwrap() as f32;
        }
        assert_eq!(p["dark"].as_bool().unwrap(), crop::is_dark(&k.gray, k.w, k.h, &b));
        assert_eq!(o[0].shape, [crop::HEIGHT, crop::width(&b)]);
        let (w, stride) = (crop::width(&b), crop::width(&b) + 3);
        let mut dst = vec![7f32; crop::HEIGHT * stride]; // what the page before left
        crop::into(&mut k.resize, &k.gray, k.w, k.h, &b, &mut dst, stride);
        for (want, got) in o[0].f32().chunks(w).zip(dst.chunks(stride)) {
            near(want, &got[..w], tol);
            assert_eq!(got[w..], [0.0; 3]);
        }
    });
}

#[test]
fn reads_ctc_output() {
    let dir = std::env::var("MODEL_DIR").expect("set MODEL_DIR to the models folder");
    let vocab = Vocab::load(Path::new(&dir).join("meta.json").as_path()).unwrap();
    each("ctc", 10, |_, p, i, _, tol| {
        let mut ids = Vec::new();
        let conf = ctc::greedy(&i[0].i64(), &i[1].f32(), i[1].shape[1], &mut ids);
        assert!((conf - p["conf"].as_f64().unwrap()).abs() <= tol, "{conf}, want {}", p["conf"]);
        let mut json = vec![b'"'];
        vocab.write(&mut json, &ids);
        json.push(b'"');
        assert_eq!(p["text"], serde_json::from_slice::<Value>(&json).unwrap());
    });
}

#[test]
fn puts_boxes_in_reading_order() {
    each("order", 6, |_, p, i, _, _| {
        let src: Vec<[f32; 5]> = i[0].f32().chunks_exact(5).map(|c| c.try_into().unwrap()).collect();
        let mut got = src.clone();
        detect::order(&mut got);
        let want: Vec<[f32; 5]> = p["order"].as_array().unwrap().iter().map(|n| src[n.as_u64().unwrap() as usize]).collect();
        assert_eq!(want, got);
    });
}

#[test]
fn groups_lines_of_similar_width() {
    each("batches", 3, |_, p, _, _, _| {
        let widths: Vec<usize> = serde_json::from_value(p["widths"].clone()).unwrap();
        let want: Vec<Vec<usize>> = serde_json::from_value(p["batches"].clone()).unwrap();
        let (mut lines, mut ends) = (Vec::new(), Vec::new());
        crop::batches(&widths, &mut lines, &mut ends);
        let mut from = 0;
        let got: Vec<Vec<usize>> = ends.iter().map(|&e| lines[std::mem::replace(&mut from, e)..e].to_vec()).collect();
        assert_eq!(want, got);
    });
}

/// The OrtApi indexes against the ones a C compiler sees in the 1.32.0 header.
#[test]
fn api_indexes_match_the_header() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let exe = std::env::temp_dir().join("ort_offsets");
    let built = std::process::Command::new("gcc")
        .arg("-I").arg(root.join("vendor/ort/include")).arg(root.join("tools/ort_offsets.c")).arg("-o").arg(&exe).status().unwrap();
    assert!(built.success());
    let out = String::from_utf8(std::process::Command::new(&exe).output().unwrap().stdout).unwrap();
    let mut want: Vec<(&str, usize)> = out.lines().map(|l| l.split_once(' ').unwrap()).map(|(n, i)| (n, i.parse().unwrap())).collect();
    let mut got = ocr::ort::INDEXES.to_vec();
    want.sort();
    got.sort();
    assert_eq!(want, got);
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut crc = !0u32;
    for &b in kind.iter().chain(data) {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = crc >> 1 ^ if crc & 1 != 0 { 0xEDB8_8320 } else { 0 };
        }
    }
    [&(data.len() as u32).to_be_bytes(), &kind[..], data, &(!crc).to_be_bytes()].concat()
}

/// A page of one pixel, with other chunks before the pixel data.
fn tiny(other: &[u8], pixels: &[&[u8]]) -> Vec<u8> {
    let head = [0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0];
    let data: Vec<u8> = pixels.iter().flat_map(|z| chunk(b"IDAT", z)).collect();
    [&b"\x89PNG\r\n\x1a\n"[..], &chunk(b"IHDR", &head), other, &data, &chunk(b"IEND", &[])].concat()
}

/// One white pixel: a stored block holding the filter byte and the pixel, then the checksum.
const WHITE: [u8; 13] = [0x78, 1, 1, 2, 0, 0xFD, 0xFF, 0, 255, 1, 1, 1, 0];

fn reads(png: &[u8]) -> bool {
    let mut k = Worker::default();
    ocr::page::decode(&mut k, png).is_ok() && k.gray[..1] == [255]
}

/// The pixel data's own checksum counts, as in the Java and Go decoders.
#[test]
fn refuses_a_wrong_pixel_checksum() {
    let mut wrong = WHITE;
    wrong[12] = 1;
    assert!(reads(&tiny(&[], &[&WHITE])));
    assert!(!reads(&tiny(&[], &[&wrong])));
}

#[test]
fn reads_pixel_data_in_pieces_and_skips_other_chunks() {
    assert!(reads(&tiny(&chunk(b"tEXt", b"a\0b"), &[&WHITE[..1], &[], &WHITE[1..8], &WHITE[8..]])));
}

#[test]
fn refuses_what_the_other_decoders_refuse() {
    let mut text = chunk(b"tEXt", b"a\0b");
    *text.last_mut().unwrap() ^= 1;
    assert!(!reads(&tiny(&text, &[&WHITE])), "wrong checksum in an optional chunk");
    let three = [0x78, 1, 1, 3, 0, 0xFC, 0xFF, 0, 255, 255, 2, 254, 2, 0];
    let adler = { let (mut a, mut b) = (1u32, 0u32); for v in [0u32, 255, 255] { a += v; b += a; } (b << 16 | a).to_be_bytes() };
    assert!(!reads(&tiny(&[], &[&[&three[..10], &adler[..]].concat()])), "more pixels than the header says");
    assert!(!reads(&tiny(&[], &[&WHITE[..9]])), "no checksum");
    assert!(!reads(&tiny(&[], &[])), "no pixels");
    let whole = tiny(&[], &[&WHITE]);
    for n in 0..whole.len() {
        assert!(!reads(&whole[..n]), "cut at {n}");
    }
}
