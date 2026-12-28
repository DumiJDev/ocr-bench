package main

import (
	"cmp"
	"math"
	"slices"
)

const (
	detStride   = 2
	detMultiple = 32
	minArea     = 2
	xShrink     = 0.15
)

func roundUp(v, m int) int { return (v + m - 1) / m * m }

// detectorInput puts the page in k.tensor as an ink map, its long side at long pixels.
func detectorInput(k *worker, long int) (h, w int, scale float64) {
	scale = float64(long) / float64(max(k.h, k.w))
	nh := max(1, int(math.RoundToEven(float64(k.h)*scale)))
	nw := max(1, int(math.RoundToEven(float64(k.w)*scale)))
	h, w = roundUp(nh, detMultiple), roundUp(nw, detMultiple)
	dst := k.tensor.floats(h * w)
	k.resize.run(k.page(), nw, nh, scale < 1, 1, -1.0/255, dst, w)
	blank(dst, nw, nh, w)
	return h, w, scale
}

// run is one horizontal run of text pixels; the first run of a component collects the others.
type run struct {
	from, to, left, right, area int
	top, bottom, prob           float64
}

// decode makes k.boxes from out[3, h, w]: text logit, distance to the top, distance to the bottom.
// Components are built from horizontal runs, so their order is that of their first pixel.
func (k *worker) decode(out []float32, h, w int) {
	runs, parent := k.runs[:0], k.parent[:0]
	above, aboveEnd := 0, 0
	for y := range h {
		start := len(runs)
		py := (float32(y) + 0.5) * detStride
		logit, top, bottom := out[y*w:][:w], out[(h+y)*w:][:w], out[(2*h+y)*w:][:w]
		for x := 0; x < len(logit); x++ {
			if !(logit[x] > 0) {
				continue
			}
			r := run{from: x}
			for ; x < len(logit) && logit[x] > 0; x++ {
				r.top += float64(py - top[x])
				r.bottom += float64(py + bottom[x])
				r.prob += 1 / (1 + math.Exp(-float64(logit[x])))
			}
			r.to, r.left, r.right, r.area = x, r.from, x, x-r.from
			id := int32(len(runs))
			runs, parent = append(runs, r), append(parent, id)
			for above < aboveEnd && runs[above].to <= r.from {
				above++
			}
			for a := above; a < aboveEnd && runs[a].from < x; a++ {
				i, j := root(parent, int32(a)), root(parent, id)
				parent[max(i, j)] = min(i, j)
			}
		}
		above, aboveEnd = start, len(runs)
	}
	// A root has the lowest index of its component: it comes before the runs added to it.
	for i := range runs {
		if p := root(parent, int32(i)); int(p) != i {
			all, r := &runs[p], &runs[i]
			all.area += r.area
			all.left = min(all.left, r.left)
			all.right = max(all.right, r.right)
			all.top += r.top
			all.bottom += r.bottom
			all.prob += r.prob
		}
	}
	k.boxes = k.boxes[:0]
	for i := range runs {
		r := &runs[i]
		if int(parent[i]) != i || r.area < minArea {
			continue
		}
		n := float64(r.area)
		y0, y1 := r.top/n, r.bottom/n
		ex := xShrink * max(1, y1-y0)
		k.boxes = append(k.boxes, box{
			float32(float64(r.left*detStride) - ex), float32(y0), float32(float64(r.right*detStride) + ex), float32(y1), float32(r.prob / n),
		})
	}
	k.runs, k.parent = runs, parent
}

func root(parent []int32, i int32) int32 {
	for parent[i] != i {
		parent[i] = parent[parent[i]]
		i = parent[i]
	}
	return i
}

func (k *worker) medianHeight() float64 {
	v := k.heights[:0]
	for i := range k.boxes {
		v = append(v, k.boxes[i][3]-k.boxes[i][1])
	}
	slices.Sort(v)
	k.heights = v
	n := len(v)
	if n%2 == 1 {
		return float64(v[n/2])
	}
	return float64((v[n/2-1] + v[n/2]) / 2)
}

// toPage turns detector pixels into page pixels, inside the page.
func (k *worker) toPage(scale float64) {
	s, limit := float32(scale), [2]float32{float32(k.w), float32(k.h)}
	for i := range k.boxes {
		b := &k.boxes[i]
		for j := range 4 {
			b[j] = min(max(b[j]/s, 0), limit[j%2])
		}
	}
}

func byLeft(a, b box) int { return cmp.Or(cmp.Compare(a[0], b[0]), cmp.Compare(a[1], b[1])) }

// readingOrder sorts boxes into rows from the top, each from the left.
func readingOrder(boxes []box) {
	middle := func(b box) float64 { return float64(b[1]) + float64(b[3]) }
	slices.SortStableFunc(boxes, func(a, b box) int { return cmp.Or(cmp.Compare(middle(a), middle(b)), byLeft(a, b)) })
	for len(boxes) > 0 {
		top, bottom, n := float64(boxes[0][1]), float64(boxes[0][3]), 1
		for ; n < len(boxes); n++ {
			t, b := float64(boxes[n][1]), float64(boxes[n][3])
			if !(min(bottom, b)-max(top, t) > 0.5*min(bottom-top, b-t)) {
				break
			}
		}
		slices.SortStableFunc(boxes[:n], byLeft)
		boxes = boxes[n:]
	}
}
