package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

type file struct {
	File  string
	Shape []int
	bytes []byte
}

type testCase struct {
	Op      string
	In, Out []file
	Params  struct {
		Area, Dark bool
		Long       int
		Scale      float64
		Box        []float32
		Text       string
		Conf       float64
		Order      []int
		Widths     []int
		Batches    [][]int
	}
	Tol float64
}

func (f file) f32() []float32 {
	r := make([]float32, len(f.bytes)/4)
	for i := range r {
		r[i] = math.Float32frombits(binary.LittleEndian.Uint32(f.bytes[4*i:]))
	}
	return r
}

func (f file) i64() []int64 {
	r := make([]int64, len(f.bytes)/8)
	for i := range r {
		r[i] = int64(binary.LittleEndian.Uint64(f.bytes[8*i:]))
	}
	return r
}

// each runs every fixture of one kind on one worker, so stale scratch data would show.
func each(t *testing.T, op string, min int, f func(t *testing.T, k *worker, c testCase)) {
	raw, err := os.ReadFile("../testdata/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var all []testCase
	if err := json.Unmarshal(raw, &all); err != nil {
		t.Fatal(err)
	}
	k, n := newWorker(), 0
	for _, c := range all {
		if c.Op != op {
			continue
		}
		n++
		for _, fs := range [][]file{c.In, c.Out} {
			for i := range fs {
				if fs[i].bytes, err = os.ReadFile("../testdata/" + fs[i].File); err != nil {
					t.Fatal(err)
				}
			}
		}
		f(t, k, c)
	}
	if n < min {
		t.Fatalf("%d cases of %s", n, op)
	}
}

func near(t *testing.T, want, got []float32, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(float64(want[i])-float64(got[i])) > tol {
			t.Fatalf("at %d: %v, want %v", i, got[i], want[i])
		}
	}
}

func setPage(k *worker, f file) {
	k.h, k.w = f.Shape[0], f.Shape[1]
	copy(k.gray.bytes(len(f.bytes)), f.bytes)
}

func TestResize(t *testing.T) {
	each(t, "resize", 9, func(t *testing.T, k *worker, c testCase) {
		setPage(k, c.In[0])
		nh, nw := c.Out[0].Shape[0], c.Out[0].Shape[1]
		stride := nw + 3
		dst := make([]float32, nh*stride)
		k.resize.run(k.page(), nw, nh, c.Params.Area, 0, 1, dst, stride)
		for y := range nh {
			want := make([]float32, nw+3)
			for x := range nw {
				want[x] = float32(c.Out[0].bytes[y*nw+x])
			}
			near(t, want[:nw], dst[y*stride:][:nw], c.Tol)
			near(t, want[nw:], dst[y*stride+nw:][:3], 0)
		}
	})
}

func TestDetectorInput(t *testing.T) {
	each(t, "det_input", 2, func(t *testing.T, k *worker, c testCase) {
		setPage(k, c.In[0])
		left := k.tensor.floats(4 << 20)
		for i := range left {
			left[i] = 7 // what the page before left
		}
		h, w, scale := detectorInput(k, c.Params.Long)
		if h != c.Out[0].Shape[0] || w != c.Out[0].Shape[1] || math.Abs(scale-c.Params.Scale) > 1e-9 {
			t.Fatalf("%d x %d at %v, want %v at %v", h, w, scale, c.Out[0].Shape, c.Params.Scale)
		}
		near(t, c.Out[0].f32(), k.tensor.floats(h*w), c.Tol)
	})
}

func TestDecodeDetector(t *testing.T) {
	each(t, "decode", 1, func(t *testing.T, k *worker, c testCase) {
		k.decode(c.In[0].f32(), c.In[0].Shape[1], c.In[0].Shape[2])
		var got []float32
		for _, b := range k.boxes {
			got = append(got, b[:]...)
		}
		near(t, c.Out[0].f32(), got, c.Tol)
	})
}

func TestCrop(t *testing.T) {
	each(t, "crop", 8, func(t *testing.T, k *worker, c testCase) {
		setPage(k, c.In[0])
		var b box
		copy(b[:], c.Params.Box)
		if got := isDark(k.page(), &b); got != c.Params.Dark {
			t.Fatalf("dark = %v", got)
		}
		w := cropWidth(&b)
		if cropHeight != c.Out[0].Shape[0] || w != c.Out[0].Shape[1] {
			t.Fatalf("%d wide, want %v", w, c.Out[0].Shape)
		}
		want, stride := c.Out[0].f32(), w+3
		dst := make([]float32, cropHeight*stride)
		for i := range dst {
			dst[i] = 7 // what the page before left
		}
		k.crop(&b, dst, stride)
		for y := range cropHeight {
			near(t, append(want[y*w:][:w:w], 0, 0, 0), dst[y*stride:][:stride], c.Tol)
		}
	})
}

func TestCTC(t *testing.T) {
	dir := os.Getenv("MODEL_DIR")
	if dir == "" {
		t.Fatal("set MODEL_DIR to the models folder")
	}
	v, err := loadVocab(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	each(t, "ctc", 10, func(t *testing.T, k *worker, c testCase) {
		ids, conf := greedy(nil, c.In[0].i64(), c.In[1].f32(), c.In[1].Shape[1])
		if math.Abs(conf-c.Params.Conf) > c.Tol {
			t.Fatalf("confidence %v, want %v", conf, c.Params.Conf)
		}
		var got string
		if err := json.Unmarshal(append(v.write([]byte{'"'}, ids), '"'), &got); err != nil {
			t.Fatal(err)
		}
		if got != c.Params.Text {
			t.Fatalf("%q, want %q", got, c.Params.Text)
		}
	})
}

func TestReadingOrder(t *testing.T) {
	each(t, "order", 6, func(t *testing.T, k *worker, c testCase) {
		src := c.In[0].f32()
		got, want := make([]box, len(src)/5), make([]box, len(src)/5)
		for i := range got {
			copy(got[i][:], src[5*i:])
			copy(want[i][:], src[5*c.Params.Order[i]:])
		}
		readingOrder(got)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%v, want %v", got, want)
		}
	})
}

func TestBatches(t *testing.T) {
	each(t, "batches", 3, func(t *testing.T, k *worker, c testCase) {
		k.batches(c.Params.Widths)
		var got [][]int
		from := 0
		for _, end := range k.batchEnd {
			got = append(got, append([]int(nil), k.byWidth[from:end]...))
			from = end
		}
		if !reflect.DeepEqual(got, c.Params.Batches) {
			t.Fatalf("%v, want %v", got, c.Params.Batches)
		}
	})
}
