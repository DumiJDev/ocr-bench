package main

import (
	"cmp"
	"math"
	"slices"
)

const (
	cropHeight    = 96
	widthMultiple = 8
	maxWidth      = 4096
	minBatchWidth = 32
	padX          = 0.3
	padY          = (3*(1+2*0.2) - 1) / 2
	maxBatch      = 64
	minWidth      = 64
	maxBatchArea  = 4096 // larger batches are slower on a CPU and hold more memory
)

// cropPlace is the padded box in whole pixels.
func cropPlace(b *box) (x0, y0, w, h int) {
	l, t, r, d := float64(b[0]), float64(b[1]), float64(b[2]), float64(b[3])
	lh := max(1, d-t)
	x0, y0 = int(math.Floor(l-padX*lh)), int(math.Floor(t-padY*lh))
	return x0, y0, max(1, int(math.Ceil(r+padX*lh))-x0), max(1, int(math.Ceil(d+padY*lh))-y0)
}

// cropWidth is the width of the line at the recognizer's scale.
func cropWidth(b *box) int {
	_, _, w, h := cropPlace(b)
	return min(max(int(math.RoundToEven(float64(w*cropHeight)/float64(h))), widthMultiple), maxWidth)
}

// crop writes the ink map of one line, with the page above and below it, to dst.
func (k *worker) crop(b *box, dst []float32, stride int) {
	win := k.page()
	dark := isDark(win, b)
	win.x0, win.y0, win.w, win.h = cropPlace(b)
	base, mul := float32(0), float32(1.0/255)
	if !dark {
		win.pad, base, mul = 255, 1, -1.0/255
	}
	w := cropWidth(b)
	k.resize.run(win, w, cropHeight, win.h > cropHeight, base, mul, dst, stride)
	blank(dst, w, cropHeight, stride)
}

// isDark tells light text on a dark ground: the bright tail of the box's histogram is the longer one.
func isDark(page window, b *box) bool {
	x0, y0 := max(0, int(b[0])), max(0, int(b[1]))
	x1, y1 := min(page.w, int(b[2])+1), min(page.h, int(b[3])+1)
	if x1 <= x0 || y1 <= y0 {
		return false
	}
	// Four tables: on plain paper one counter would wait for itself at every pixel.
	var hist, h1, h2, h3 [256]int
	for y := y0; y < y1; y++ {
		row := page.img[y*page.w+x0 : y*page.w+x1]
		for ; len(row) >= 4; row = row[4:] {
			hist[row[0]]++
			h1[row[1]]++
			h2[row[2]]++
			h3[row[3]]++
		}
		for _, p := range row {
			hist[p]++
		}
	}
	for v := range hist {
		hist[v] += h1[v] + h2[v] + h3[v]
	}
	n := (x1 - x0) * (y1 - y0)
	lo, mid, hi := percentile(&hist, n, 0.02), percentile(&hist, n, 0.5), percentile(&hist, n, 0.98)
	return hi-mid > 2*(mid-lo)+8
}

func percentile(hist *[256]int, n int, q float64) float64 {
	x := q * float64(n-1)
	i := int(x)
	lo := smallest(hist, i)
	return lo + (smallest(hist, min(i+1, n-1))-lo)*(x-float64(i))
}

// smallest is the i-th smallest pixel.
func smallest(hist *[256]int, i int) float64 {
	seen := 0
	for v, c := range hist {
		if seen += c; seen > i {
			return float64(v)
		}
	}
	return 255
}

// batches groups lines of similar width: k.byWidth holds line numbers, and batch b ends at k.batchEnd[b].
func (k *worker) batches(widths []int) {
	k.byWidth = sized(k.byWidth, len(widths))
	for i := range k.byWidth {
		k.byWidth[i] = i
	}
	slices.SortFunc(k.byWidth, func(a, b int) int { return cmp.Or(cmp.Compare(widths[a], widths[b]), cmp.Compare(a, b)) })
	k.batchEnd = k.batchEnd[:0]
	from, first := 0, 0
	for i, line := range k.byWidth {
		w, size := max(widths[line], minWidth), i-from
		if size > 0 && (size >= maxBatch || float64(w) > 1.3*float64(first) || (size+1)*w > maxBatchArea) {
			k.batchEnd = append(k.batchEnd, i)
			from = i
		}
		if i == from {
			first = w
		}
	}
	if from < len(k.byWidth) {
		k.batchEnd = append(k.batchEnd, len(k.byWidth))
	}
}
