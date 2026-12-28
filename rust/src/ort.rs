//! ONNX Runtime through its C API, with no copy of the tensors.
use crate::{Error, crop::HEIGHT};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::null_mut;

/// A pointer to one of ONNX Runtime's opaque types.
type Ptr = *mut c_void;

const API_VERSION: u32 = 32;
const WARNING: c_int = 2;
const ENABLE_ALL: c_int = 99;
const FLOAT: c_int = 1;
const INT64: c_int = 7;

#[repr(C)]
struct ApiBase {
    get_api: unsafe extern "C" fn(u32) -> *const Ptr,
}

unsafe extern "C" {
    fn OrtGetApiBase() -> *const ApiBase;
}

/// The functions this service calls. The API is a table; INDEXES says where each one is.
macro_rules! api {
    ($($name:ident = $index:literal: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?),* }

        /// Checked against the C header by a test.
        pub const INDEXES: &[(&str, usize)] = &[$((stringify!($name), $index)),*];

        impl Api {
            /// SAFETY: table is the OrtApi of version 32.
            unsafe fn load(table: *const Ptr) -> Api {
                unsafe { Api { $($name: std::mem::transmute::<Ptr, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(*table.add($index))),* } }
            }
        }
    };
}

api! {
    GetErrorMessage = 2: fn(Ptr) -> *const c_char;
    CreateEnv = 3: fn(c_int, *const c_char, *mut Ptr) -> Ptr;
    CreateSession = 7: fn(Ptr, *const c_char, Ptr, *mut Ptr) -> Ptr;
    Run = 9: fn(Ptr, Ptr, *const *const c_char, *const Ptr, usize, *const *const c_char, usize, *mut Ptr) -> Ptr;
    CreateSessionOptions = 10: fn(*mut Ptr) -> Ptr;
    DisableCpuMemArena = 19: fn(Ptr) -> Ptr;
    SetSessionGraphOptimizationLevel = 23: fn(Ptr, c_int) -> Ptr;
    SetIntraOpNumThreads = 24: fn(Ptr, c_int) -> Ptr;
    SetInterOpNumThreads = 25: fn(Ptr, c_int) -> Ptr;
    CreateTensorWithDataAsOrtValue = 49: fn(Ptr, *const c_void, usize, *const i64, usize, c_int, *mut Ptr) -> Ptr;
    GetTensorMutableData = 51: fn(Ptr, *mut Ptr) -> Ptr;
    GetDimensionsCount = 61: fn(Ptr, *mut usize) -> Ptr;
    GetDimensions = 62: fn(Ptr, *mut i64, usize) -> Ptr;
    GetTensorTypeAndShape = 65: fn(Ptr, *mut Ptr) -> Ptr;
    CreateCpuMemoryInfo = 69: fn(c_int, c_int, *mut Ptr) -> Ptr;
    ReleaseStatus = 93: fn(Ptr);
    ReleaseValue = 96: fn(Ptr);
    ReleaseTensorTypeAndShapeInfo = 99: fn(Ptr);
    ReleaseSessionOptions = 100: fn(Ptr);
}

pub struct Ort {
    api: Api,
    memory: Ptr,
    det: Ptr,
    rec: Ptr,
}

// SAFETY: OrtSession::Run may be called from several threads, and the rest is read only.
unsafe impl Send for Ort {}
unsafe impl Sync for Ort {}

/// Pointers of ONNX Runtime's, whose environment and options several threads may use.
struct Shared<T>(T);
// SAFETY: as said, and each session pointer has one user.
unsafe impl<T> Send for Shared<T> {}

/// A tensor of ONNX Runtime's, released on drop.
pub struct Value<'a> {
    ort: &'a Ort,
    ptr: Ptr,
}

impl Drop for Value<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.ort.api.ReleaseValue)(self.ptr) }
        }
    }
}

impl Value<'_> {
    /// The dimensions (1s first when there are fewer than three; the last three when more) and data.
    /// T must be the tensor's element type.
    fn view<T>(&self) -> Result<([usize; 3], &[T]), Error> {
        let (api, mut info, mut rank, mut dims, mut data) = (&self.ort.api, null_mut(), 0, [0i64; 8], null_mut());
        unsafe {
            self.ort.check((api.GetTensorTypeAndShape)(self.ptr, &mut info))?;
            let r = self.ort.check((api.GetDimensionsCount)(info, &mut rank));
            let r = r.and_then(|_| self.ort.check((api.GetDimensions)(info, dims.as_mut_ptr(), rank.min(8))));
            (api.ReleaseTensorTypeAndShapeInfo)(info);
            r?;
            self.ort.check((api.GetTensorMutableData)(self.ptr, &mut data))?;
            let dims = &dims[..rank.min(8)];
            let n = dims.iter().product::<i64>() as usize;
            let mut last = [1; 3];
            for (to, &d) in last.iter_mut().rev().zip(dims.iter().rev()) {
                *to = d as usize;
            }
            Ok((last, if n == 0 { &[] } else { std::slice::from_raw_parts(data as *const T, n) }))
        }
    }
}

/// The recognizer's answer for a batch.
pub struct Reading<'a> {
    ids: Value<'a>,
    lengths: Value<'a>,
    logits: Value<'a>,
}

impl Reading<'_> {
    /// (steps, classes, ids [b, steps], lengths [b], logits [b, steps, classes])
    #[allow(clippy::type_complexity)]
    pub fn view(&self) -> Result<(usize, usize, &[i64], &[i64], &[f32]), Error> {
        let ([_, steps, classes], logits) = self.logits.view()?;
        Ok((steps, classes, self.ids.view()?.1, self.lengths.view()?.1, logits))
    }
}

pub struct Detection<'a>(Value<'a>);

impl Detection<'_> {
    /// (height, width, data [3, height, width])
    pub fn view(&self) -> Result<(usize, usize, &[f32]), Error> {
        let ([_, h, w], data) = self.0.view()?;
        Ok((h, w, data))
    }
}

impl Ort {
    pub fn new(models: &Path, threads: i32) -> Result<Self, Error> {
        unsafe {
            let table = ((*OrtGetApiBase()).get_api)(API_VERSION);
            if table.is_null() {
                return Err(Error::Internal("ONNX Runtime without this API version".into()));
            }
            let mut ort = Ort { api: Api::load(table), memory: null_mut(), det: null_mut(), rec: null_mut() };
            let (mut memory, mut sessions) = (null_mut(), [null_mut(); 2]);
            let api = &ort.api;
            let (mut env, mut options) = (null_mut(), null_mut());
            ort.check((api.CreateEnv)(WARNING, c"ocr".as_ptr(), &mut env))?;
            ort.check((api.CreateSessionOptions)(&mut options))?;
            ort.check((api.SetIntraOpNumThreads)(options, threads))?;
            ort.check((api.SetInterOpNumThreads)(options, 1))?;
            ort.check((api.SetSessionGraphOptimizationLevel)(options, ENABLE_ALL))?;
            ort.check((api.DisableCpuMemArena)(options))?;
            ort.check((api.CreateCpuMemoryInfo)(0, 0, &mut memory))?;
            // Both models at once: this is most of the start-up time.
            let open = |name: &str, session: &mut Ptr| {
                let path = CString::new(models.join(name).to_string_lossy().as_bytes()).unwrap();
                ort.check((api.CreateSession)(env, path.as_ptr(), options, session))
            };
            let shared = Shared(&open);
            let [det, rec] = &mut sessions;
            let rec = Shared(rec);
            let (first, second) = std::thread::scope(|s| {
                let second = s.spawn(move || {
                    let (open, rec) = (shared, rec);
                    open.0("rec.onnx", rec.0)
                });
                (open("det.onnx", det), second.join().unwrap())
            });
            first.and(second)?;
            (api.ReleaseSessionOptions)(options);
            (ort.memory, [ort.det, ort.rec]) = (memory, sessions);
            Ok(ort)
        }
    }

    fn check(&self, status: Ptr) -> Result<(), Error> {
        if status.is_null() {
            return Ok(());
        }
        unsafe {
            let text = CStr::from_ptr((self.api.GetErrorMessage)(status)).to_string_lossy().into_owned();
            (self.api.ReleaseStatus)(status);
            Err(Error::Internal(format!("ONNX Runtime: {text}")))
        }
    }

    fn input<T>(&self, data: &[T], shape: &[i64], kind: c_int) -> Result<Value<'_>, Error> {
        let mut v = Value { ort: self, ptr: null_mut() };
        // SAFETY: ONNX Runtime only reads inputs, and callers drop the value before the data.
        self.check(unsafe {
            (self.api.CreateTensorWithDataAsOrtValue)(
                self.memory, data.as_ptr().cast(), size_of_val(data), shape.as_ptr(), shape.len(), kind, &mut v.ptr)
        })?;
        Ok(v)
    }

    fn run<const I: usize, const O: usize>(&self, session: Ptr, names: [&CStr; I], inputs: [&Value; I], out: [&CStr; O]) -> Result<[Value<'_>; O], Error> {
        let names: [*const c_char; I] = names.map(CStr::as_ptr);
        let inputs: [Ptr; I] = inputs.map(|v| v.ptr);
        let out: [*const c_char; O] = out.map(CStr::as_ptr);
        let mut results = [null_mut(); O];
        let status = unsafe {
            (self.api.Run)(session, null_mut(), names.as_ptr(), inputs.as_ptr(), I, out.as_ptr(), O, results.as_mut_ptr())
        };
        let values = results.map(|ptr| Value { ort: self, ptr });
        self.check(status)?;
        Ok(values)
    }

    /// x: [1, 1, h, w]
    pub fn det(&self, x: &[f32], h: usize, w: usize) -> Result<Detection<'_>, Error> {
        let x = self.input(&x[..h * w], &[1, 1, h as i64, w as i64], FLOAT)?;
        let [out] = self.run(self.det, [c"x"], [&x], [c"out"])?;
        Ok(Detection(out))
    }

    /// x: [b, 1, 96, w], widths: [b]
    pub fn rec(&self, x: &[f32], widths: &[i64], w: usize) -> Result<Reading<'_>, Error> {
        let b = widths.len();
        let x = self.input(&x[..b * HEIGHT * w], &[b as i64, 1, HEIGHT as i64, w as i64], FLOAT)?;
        let widths = self.input(widths, &[b as i64], INT64)?;
        let [ids, lengths, logits] = self.run(self.rec, [c"x", c"widths"], [&x, &widths], [c"ids", c"lengths", c"logits"])?;
        Ok(Reading { ids, lengths, logits })
    }
}
