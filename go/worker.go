package main

// #include <stdlib.h>
import "C"

import (
	"unsafe"
)

// cbuf is a growable malloc'd buffer: pixels, tensors and request bodies stay out of the Go heap.
type cbuf struct {
	p unsafe.Pointer
	n int
}

// bytes returns the first n bytes. The old contents are lost when the buffer grows.
func (b *cbuf) bytes(n int) []byte {
	if n > b.n {
		b.free()
		b.alloc(n)
	}
	return unsafe.Slice((*byte)(b.p), n)
}

func (b *cbuf) alloc(n int) {
	n = (n + 63) &^ 63
	b.p = C.aligned_alloc(64, C.size_t(n))
	if b.p == nil {
		panic("out of memory")
	}
	b.n = n
}

// grow doubles the buffer, keeping its first used bytes.
func (b *cbuf) grow(used int) {
	bigger := cbuf{}
	bigger.alloc(max(65536, 2*b.n))
	copy(unsafe.Slice((*byte)(bigger.p), used), unsafe.Slice((*byte)(b.p), used))
	b.free()
	*b = bigger
}

func (b *cbuf) floats(n int) []float32 {
	b.bytes(4 * n)
	return unsafe.Slice((*float32)(b.p), n)
}

func (b *cbuf) int64s(n int) []int64 {
	b.bytes(8 * n)
	return unsafe.Slice((*int64)(b.p), n)
}

func (b *cbuf) free() {
	C.free(b.p)
	*b = cbuf{}
}

// box is x0, y0, x1, y1, score.
type box [5]float32

type lineText struct {
	from, to int // in worker.ids
	conf     float64
}

// worker holds everything one page-reading goroutine reuses from page to page.
type worker struct {
	gray    cbuf
	w, h    int
	inflate inflater
	resize  resizer

	tensor, widths cbuf

	runs    []run
	parent  []int32
	boxes   []box
	heights []float32

	cropWidths []int
	byWidth    []int
	batchEnd   []int
	ids        []int32
	lines      []lineText
}

func newWorker() *worker { return &worker{} }

func (k *worker) page() window {
	return window{img: k.gray.bytes(k.w * k.h), imgW: k.w, imgH: k.h, w: k.w, h: k.h}
}

// sized returns s with length n, reusing its memory; the contents are unspecified.
func sized[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	return s[:n]
}
