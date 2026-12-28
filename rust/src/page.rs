//! Decoder for 8-bit grayscale, non-interlaced PNG.
use crate::{Error, worker::Worker};

const MAX_PIXELS: usize = 50_000_000;
const MAX_SIDE: usize = 32_768;

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// The type and data of the chunk at the start of b, and what comes after it.
fn chunk(b: &[u8]) -> Result<(&[u8], &[u8], &[u8]), Error> {
    let truncated = Error::BadImage("truncated");
    if b.len() < 12 {
        return Err(truncated);
    }
    let Some((body, rest)) = b[4..].split_at_checked(be32(b) as usize + 4).filter(|(_, rest)| rest.len() >= 4) else {
        return Err(truncated);
    };
    if crc32fast::hash(body) != be32(rest) {
        return Err(Error::BadImage("bad checksum"));
    }
    Ok((&body[..4], &body[4..], &rest[4..]))
}

/// Leaves the pixels in k.gray and the size in k.w, k.h.
pub fn decode(k: &mut Worker, body: &[u8]) -> Result<(), Error> {
    let Some(b) = body.strip_prefix(b"\x89PNG\r\n\x1a\n") else {
        return Err(Error::BadImage("not a PNG"));
    };
    let (kind, head, mut b) = chunk(b)?;
    if kind != b"IHDR" || head.len() != 13 {
        return Err(Error::BadImage("not a PNG"));
    }
    let (w, h) = (be32(head) as usize, be32(&head[4..]) as usize);
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE || w * h > MAX_PIXELS {
        return Err(Error::BadImage("bad dimensions"));
    }
    if head[8..] != [8, 0, 0, 0, 0] {
        return Err(Error::BadImage("only 8-bit grayscale, non-interlaced"));
    }
    // The size is known, so the data is unpacked straight into its place. The filtered rows are one byte
    // longer than the pixels, which then move up.
    k.gray.resize((w + 1) * h, 0);
    let corrupt = Error::BadImage("corrupt pixel data");
    let (mut inflate, mut at) = (fdeflate::Decompressor::new(), 0);
    loop {
        let (kind, mut data, rest) = chunk(b)?;
        b = rest;
        if kind == b"IEND" {
            break;
        }
        while kind == b"IDAT" && !data.is_empty() && !inflate.is_done() {
            let Ok((read, written)) = inflate.read(data, &mut k.gray, at, false) else {
                return Err(corrupt);
            };
            if read == 0 && written == 0 {
                return Err(corrupt); // more pixels than the header says
            }
            data = &data[read..];
            at += written;
        }
    }
    if !inflate.is_done() || at != k.gray.len() {
        return Err(corrupt);
    }
    (k.w, k.h) = (w, h);
    let zero = vec![0; w];
    for y in 0..h {
        let (done, todo) = k.gray.split_at_mut(y * w);
        let filter = todo[y];
        todo.copy_within(y + 1..y + 1 + w, 0);
        unfilter(filter, &mut todo[..w], if y > 0 { &done[(y - 1) * w..] } else { &zero })?;
    }
    k.gray.truncate(w * h);
    Ok(())
}

/// Undoes the filter of one row in place.
fn unfilter(filter: u8, row: &mut [u8], above: &[u8]) -> Result<(), Error> {
    let mut a = 0;
    match filter {
        0 => {}
        1 => {
            for v in row {
                a = v.wrapping_add(a);
                *v = a;
            }
        }
        2 => {
            for (v, &up) in row.iter_mut().zip(above) {
                *v = v.wrapping_add(up);
            }
        }
        3 => {
            for (v, &up) in row.iter_mut().zip(above) {
                a = v.wrapping_add(((a as u16 + up as u16) >> 1) as u8);
                *v = a;
            }
        }
        4 => {
            let (mut left, mut c) = (0i32, 0i32);
            for (v, &up) in row.iter_mut().zip(above) {
                let up = up as i32;
                let (pa, pb) = (up - c, left - c);
                let pc = (pa + pb).abs();
                let (pa, pb) = (pa.abs(), pb.abs());
                let p = if pb < pa { up } else { left };
                let p = if pc < pa.min(pb) { c } else { p };
                left = (*v as i32 + p) & 255;
                *v = left as u8;
                c = up;
            }
        }
        _ => return Err(Error::BadImage("bad filter")),
    }
    Ok(())
}
