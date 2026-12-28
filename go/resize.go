package main

import "math"

// window is part of an image, or more than it: outside the image it holds pad.
type window struct {
	img        []byte
	imgW, imgH int
	x0, y0     int
	w, h       int
	pad        byte
}

// row returns row y of the window: a slice of the image when it lies inside, else built in own.
func (w *window) row(y int, own []byte) []byte {
	own = own[:w.w]
	y += w.y0
	if y < 0 || y >= w.imgH {
		fill(own, w.pad)
		return own
	}
	line := w.img[y*w.imgW:][:w.imgW]
	if w.x0 >= 0 && w.x0+w.w <= w.imgW {
		return line[w.x0:][:w.w]
	}
	a := min(max(-w.x0, 0), w.w)
	b := min(max(w.imgW-w.x0, a), w.w)
	fill(own[:a], w.pad)
	if b > a {
		copy(own[a:b], line[w.x0+a:])
	}
	fill(own[b:], w.pad)
	return own
}

func fill(b []byte, v byte) {
	for i := range b {
		b[i] = v
	}
}

// span is the source pixels under one output pixel: whole ones from..to, and a part of one on each side.
type span struct {
	from, to         int
	first, mid, last float32
}

func spanAt(d int, scale float64, n int) span {
	f1 := float64(d) * scale
	f2 := f1 + scale
	cell := min(scale, float64(n)-f1)
	to := min(int(math.Floor(f2)), n-1)
	from := min(int(math.Ceil(f1)), to)
	s := span{from: from, to: to, mid: float32(1 / cell)}
	if before := float64(from) - f1; before > 1e-3 {
		s.first = float32(before / cell)
	}
	if after := f2 - float64(to); after > 1e-3 {
		s.last = float32(min(after, 1, cell) / cell)
	}
	return s
}

// start is the first source pixel with a weight.
func (s *span) start() int {
	if s.first > 0 {
		return s.from - 1
	}
	return s.from
}

// weight is the weight of source pixel i, from start() on.
func (s *span) weight(i int) float32 {
	switch {
	case i < s.from:
		return s.first
	case i < s.to:
		return s.mid
	case i == s.to:
		return s.last
	}
	return 0
}

// resizer does OpenCV's INTER_AREA and INTER_LINEAR for gray images, straight into a float tensor.
type resizer struct {
	rows       [3][]byte
	acc, line  []float32
	at, frac   []int32
	weights    []float32
	sum0, sum1 []int32
}

// run resizes the window to nw x nh. Each pixel, rounded to 0..255, is written as base + pixel*mul
// to dst[y*stride+x].
func (r *resizer) run(win window, nw, nh int, area bool, base, mul float32, dst []float32, stride int) {
	for i := range r.rows {
		r.rows[i] = sized(r.rows[i], win.w)
	}
	if area && win.w >= nw && win.h >= nh {
		r.shrink(&win, nw, nh, base, mul, dst, stride)
	} else {
		r.linear(&win, nw, nh, area, base, mul, dst, stride)
	}
}

// blank puts zero in all of dst but the nw x nh pixels that run writes: the tensor still holds the page before.
func blank(dst []float32, nw, nh, stride int) {
	for y := range nh {
		clear(dst[y*stride+nw:][:stride-nw])
	}
	clear(dst[nh*stride:])
}

// shrink adds whole source rows with one weight first, then sums columns once per output row.
func (r *resizer) shrink(win *window, nw, nh int, base, mul float32, dst []float32, stride int) {
	sx, sy := float64(win.w)/float64(nw), float64(win.h)/float64(nh)
	// Four taps cover the span of an output pixel up to a scale of 3; larger scales take turns of four.
	turns := (int(math.Ceil(sx)) + 1 + 3) / 4
	// The kernel makes eight pixels at a time; those past the end get no weight.
	wide := roundUp(nw, 8)
	r.at, r.weights, r.line = sized(r.at, wide*turns), sized(r.weights, wide*turns*4), sized(r.line, wide)
	clear(r.at)
	clear(r.weights)
	for d := range nw {
		s := spanAt(d, sx, win.w)
		for t := range turns {
			from := s.start() + 4*t
			if from+8 > win.w+4*turns+4 {
				panic("a weight outside the row") // taps relies on this
			}
			r.at[t*wide+d] = int32(from)
			for i := range 4 {
				r.weights[t*wide*4+tap(d, i)] = s.weight(from + i)
			}
		}
	}
	r.acc = sized(r.acc, win.w+4*turns+4)
	acc := r.acc[:win.w]
	clear(r.acc[win.w:])
	// For exact halves OpenCV rounds ties up, not to even; sums of four pixels end in .0, .25, .5 or .75.
	bias := float32(0)
	if win.w == 2*nw && win.h == 2*nh {
		bias = 0.125
	}
	for y := range nh {
		s := spanAt(y, sy, win.h)
		start, end := s.start(), s.to
		if s.last > 0 {
			end++
		}
		for i := start; i < end; i += 3 {
			var rows [3][]byte
			var w [3]float32
			n := min(3, end-i)
			for j := range n {
				rows[j], w[j] = win.row(i+j, r.rows[j]), s.weight(i+j)
			}
			addRows(acc, rows[:n], w[:n], i == start)
		}
		for t := range turns {
			taps(r.line, r.acc, r.at[t*wide:], r.weights[t*wide*4:], t > 0)
		}
		emit(dst[y*stride:][:nw], r.line[:nw], bias, base, mul)
	}
}

// linear is OpenCV's 8-bit linear rule, in the same 11-bit fixed point, so that the pixels are the same ones.
func (r *resizer) linear(win *window, nw, nh int, area bool, base, mul float32, dst []float32, stride int) {
	r.at, r.frac, r.sum0, r.sum1 = sized(r.at, nw), sized(r.frac, nw), sized(r.sum0, nw), sized(r.sum1, nw)
	// From output pixel "inner" on, the right neighbour would be outside.
	inner := nw
	for d := range nw {
		s, f := place(d, nw, win.w, area)
		if s < 0 {
			s, f = 0, 0
		}
		if s >= win.w-1 {
			s, f, inner = win.w-1, 0, min(inner, d)
		}
		r.at[d], r.frac[d] = int32(s), f
	}
	have0, have1 := -1, -1
	for y := range nh {
		s, f := place(y, nh, win.h, area)
		s0, s1 := min(max(s, 0), win.h-1), min(max(s+1, 0), win.h-1)
		if have1 == s0 && have0 != s0 {
			r.sum0, r.sum1 = r.sum1, r.sum0
			have0, have1 = s0, -1
		}
		if have0 != s0 {
			r.columns(r.sum0, win.row(s0, r.rows[0]), inner)
			have0 = s0
		}
		if have1 != s1 {
			r.columns(r.sum1, win.row(s1, r.rows[0]), inner)
			have1 = s1
		}
		blend(dst[y*stride:][:nw], r.sum0, r.sum1, f, base, mul)
	}
}

// place is the source position of output pixel d, and the 11-bit weight of the pixel after it.
func place(d, out, n int, area bool) (int, int32) {
	inverse := float64(out) / float64(n)
	scale := 1 / inverse
	var s int
	var f float32
	if area { // OpenCV's rule when INTER_AREA has to enlarge an axis
		s = int(math.Floor(float64(d) * scale))
		f = max(0, float32(float64(d+1)-float64(float64(s+1)*inverse)))
		f -= float32(math.Floor(float64(f)))
	} else {
		p := float32(float64((float64(d)+0.5)*scale) - 0.5)
		s = int(math.Floor(float64(p)))
		f = p - float32(s)
	}
	return s, int32(math.RoundToEven(float64(f * 2048)))
}

func (r *resizer) columns(out []int32, row []byte, inner int) {
	at, frac := r.at[:len(out)], r.frac[:len(out)]
	for x := range inner {
		p := row[at[x]:][:2]
		a, b := int32(p[0]), int32(p[1])
		out[x] = a<<11 + (b-a)*frac[x]
	}
	for x := inner; x < len(out); x++ {
		out[x] = int32(row[at[x]]) << 11
	}
}
