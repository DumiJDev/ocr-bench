package main

/*
#cgo CFLAGS: -I${SRCDIR}/../vendor/ort/include
#cgo LDFLAGS: -L${SRCDIR}/../vendor/ort/lib -lonnxruntime -Wl,-rpath,/opt/ort
#include <stdlib.h>
#include <onnxruntime_c_api.h>

// The API is a table of function pointers, which Go cannot call: these are the calls it needs.
#define TRY(call) do { OrtStatus *s = (call); if (s) return s; } while (0)

typedef struct {
	const OrtApi *api;
	OrtMemoryInfo *memory;
	OrtSession *det, *rec;
	OrtEnv *env;
	OrtSessionOptions *options; // while the models are opened
} ort_t;

typedef struct {
	OrtValue *value[3];
	void *data[3];
	int64_t dims[3]; // the last three of the last output
} result_t;

static OrtStatus *ort_open(ort_t *o, int threads) {
	const OrtApi *a = o->api;
	TRY(a->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ocr", &o->env));
	TRY(a->CreateSessionOptions(&o->options));
	TRY(a->SetIntraOpNumThreads(o->options, threads));
	TRY(a->SetInterOpNumThreads(o->options, 1));
	TRY(a->SetSessionGraphOptimizationLevel(o->options, ORT_ENABLE_ALL));
	TRY(a->DisableCpuMemArena(o->options));
	TRY(a->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &o->memory));
	return NULL;
}

static OrtStatus *ort_model(const ort_t *o, const char *path, OrtSession **session) {
	return o->api->CreateSession(o->env, path, o->options, session);
}

static void ort_opened(ort_t *o) { o->api->ReleaseSessionOptions(o->options); }

static const OrtApi *ort_api(void) { return OrtGetApiBase()->GetApi(ORT_API_VERSION); }

static void ort_release(const OrtApi *a, result_t *r) {
	for (int i = 0; i < 3; i++) {
		if (r->value[i]) a->ReleaseValue(r->value[i]);
		r->value[i] = NULL;
	}
}

static OrtStatus *outputs(const OrtApi *a, result_t *r, int n) {
	for (int i = 0; i < n; i++) TRY(a->GetTensorMutableData(r->value[i], &r->data[i]));
	OrtTensorTypeAndShapeInfo *info;
	size_t rank = 0;
	int64_t dims[8] = {0};
	TRY(a->GetTensorTypeAndShape(r->value[n - 1], &info));
	OrtStatus *s = a->GetDimensionsCount(info, &rank);
	if (!s) s = a->GetDimensions(info, dims, rank < 8 ? rank : 8);
	a->ReleaseTensorTypeAndShapeInfo(info);
	if (s) return s;
	for (int i = 0; i < 3; i++) r->dims[i] = dims[rank - 3 + i];
	return NULL;
}

static OrtStatus *run(const ort_t *o, OrtSession *session, float *x, int64_t b, int64_t h, int64_t w,
                      int64_t *widths, const char *const *out, int nout, result_t *r) {
	static const char *const in[] = {"x", "widths"};
	const OrtApi *a = o->api;
	const int64_t shape[] = {b, 1, h, w};
	OrtValue *v[2] = {NULL, NULL};
	OrtStatus *s = a->CreateTensorWithDataAsOrtValue(o->memory, x, 4 * b * h * w, shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v[0]);
	if (!s && widths) s = a->CreateTensorWithDataAsOrtValue(o->memory, widths, 8 * b, shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &v[1]);
	if (!s) s = a->Run(session, NULL, in, (const OrtValue *const *)v, widths ? 2 : 1, out, nout, r->value);
	for (int i = 0; i < 2; i++) if (v[i]) a->ReleaseValue(v[i]);
	return s ? s : outputs(a, r, nout);
}

static OrtStatus *ort_det(const ort_t *o, float *x, int64_t h, int64_t w, result_t *r) {
	static const char *const out[] = {"out"};
	return run(o, o->det, x, 1, h, w, NULL, out, 1, r);
}

static OrtStatus *ort_rec(const ort_t *o, float *x, int64_t b, int64_t w, int64_t *widths, result_t *r) {
	static const char *const out[] = {"ids", "lengths", "logits"};
	return run(o, o->rec, x, b, 96, w, widths, out, 3, r);
}

static const char *ort_message(const OrtApi *a, OrtStatus *s) { return a->GetErrorMessage(s); }
static void ort_free_status(const OrtApi *a, OrtStatus *s) { a->ReleaseStatus(s); }
*/
import "C"

import (
	"errors"
	"path/filepath"
	"unsafe"
)

// runtime is ONNX Runtime with both models, through its C API and with no copy of the tensors.
type runtime struct{ c C.ort_t }

// result is the outputs of one model call; its slices are valid until release.
type result struct {
	r  *runtime
	c  C.result_t
	d1 int // the last two dimensions of the last output
	d2 int
}

func (r *runtime) check(s *C.OrtStatus) error {
	if s == nil {
		return nil
	}
	defer C.ort_free_status(r.c.api, s)
	return errors.New("ONNX Runtime: " + C.GoString(C.ort_message(r.c.api, s)))
}

func openRuntime(models string, threads int) (*runtime, error) {
	r := &runtime{}
	if r.c.api = C.ort_api(); r.c.api == nil {
		return nil, errors.New("ONNX Runtime without this API version")
	}
	if err := r.check(C.ort_open(&r.c, C.int(threads))); err != nil {
		return nil, err
	}
	defer C.ort_opened(&r.c)
	open := func(name string, session **C.OrtSession) error {
		path := C.CString(filepath.Join(models, name))
		defer C.free(unsafe.Pointer(path))
		return r.check(C.ort_model(&r.c, path, session))
	}
	// Both models at once: this is most of the start-up time.
	var det, rec *C.OrtSession
	second := make(chan error)
	go func() { second <- open("rec.onnx", &rec) }()
	err := errors.Join(open("det.onnx", &det), <-second)
	r.c.det, r.c.rec = det, rec
	return r, err
}

func (o *result) finish(s *C.OrtStatus) error {
	o.d1, o.d2 = int(o.c.dims[1]), int(o.c.dims[2])
	return o.r.check(s)
}

// det runs the line detector on x [1, 1, h, w].
func (r *runtime) det(x []float32, h, w int, o *result) error {
	o.r = r
	return o.finish(C.ort_det(&r.c, (*C.float)(&x[0]), C.int64_t(h), C.int64_t(w), &o.c))
}

// rec runs the recognizer on x [len(widths), 1, 96, w].
func (r *runtime) rec(x []float32, widths []int64, w int, o *result) error {
	o.r = r
	return o.finish(C.ort_rec(&r.c, (*C.float)(&x[0]), C.int64_t(len(widths)), C.int64_t(w), (*C.int64_t)(&widths[0]), &o.c))
}

func (o *result) floats(i, n int) []float32 { return unsafe.Slice((*float32)(o.c.data[i]), n) }
func (o *result) int64s(i, n int) []int64   { return unsafe.Slice((*int64)(o.c.data[i]), n) }
func (o *result) release()                  { C.ort_release(o.r.c.api, &o.c) }
