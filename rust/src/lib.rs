//! OCR service: PNG page in, text lines out.
pub mod crop;
pub mod ctc;
pub mod detect;
pub mod ort;
pub mod page;
pub mod pipeline;
pub mod resize;
pub mod server;
mod simd;
pub mod vocab;
pub mod worker;

#[derive(Debug)]
pub enum Error {
    /// The body is not a PNG this service reads: HTTP 400.
    BadImage(&'static str),
    Internal(String),
}
