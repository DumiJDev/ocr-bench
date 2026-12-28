package main

import (
	"simd/archsimd"
	"unsafe"
)

// The inner loops that take most of this service's own time, eight floats at a time.
//
// Each one ends its vector part with ClearAVXUpperBits: Go's scalar code uses the older SSE instructions,
// which run many times slower while the upper halves of the registers are in use.
//
// They go through memory with pointers. Go makes some ten instructions of s[x:], bounds check included, for each
// one that does the work. The lengths are checked once, before the loop.

// eight points to s[x:x+8], which the caller has made sure of.
func eight[T any](s *T, x int) *[8]T {
	return (*[8]T)(unsafe.Add(unsafe.Pointer(s), x*int(unsafe.Sizeof(*s))))
}

// magic, added to a small float, rounds it to an integer (ties to even), left in the low bits.
const magic = 0x1.8p23

// addRows does acc[x] += the sum of rows[n][x] * w[n] for one to three rows, or = when first.
// Several rows in one pass: the sums are read and written once, not once per row.
func addRows(acc []float32, rows [][]byte, w []float32, first bool) {
	if len(acc) == 0 {
		return
	}
	sum := &acc[0]
	a, wa := &rows[0][:len(acc)][0], archsimd.BroadcastFloat32x8(w[0])
	x, end := 0, len(acc)-15
	if first {
		// What the sums hold is then of no interest, and nothing is faster than reading zeros.
		clear(acc)
	}
	switch len(rows) {
	case 1:
		for ; x < end; x += 8 {
			pixels(a, x).MulAdd(wa, archsimd.LoadFloat32x8Array(eight(sum, x))).StoreArray(eight(sum, x))
		}
	case 2:
		b, wb := &rows[1][:len(acc)][0], archsimd.BroadcastFloat32x8(w[1])
		for ; x < end; x += 8 {
			pixels(b, x).MulAdd(wb, pixels(a, x).MulAdd(wa, archsimd.LoadFloat32x8Array(eight(sum, x)))).StoreArray(eight(sum, x))
		}
	case 3:
		b, wb := &rows[1][:len(acc)][0], archsimd.BroadcastFloat32x8(w[1])
		c, wc := &rows[2][:len(acc)][0], archsimd.BroadcastFloat32x8(w[2])
		for ; x < end; x += 8 {
			pixels(c, x).MulAdd(wc, pixels(b, x).MulAdd(wb, pixels(a, x).MulAdd(wa, archsimd.LoadFloat32x8Array(eight(sum, x))))).StoreArray(eight(sum, x))
		}
	}
	archsimd.ClearAVXUpperBits()
	for ; x < len(acc); x++ {
		for n, r := range rows {
			acc[x] += float32(r[x]) * w[n]
		}
	}
}

// pixels is row[x:x+8] as floats; it reads 16 bytes.
func pixels(row *byte, x int) archsimd.Float32x8 {
	return archsimd.LoadUint8x16Array((*[16]byte)(unsafe.Add(unsafe.Pointer(row), x))).ExtendLo8ToUint32().BitsToInt32().ConvertToFloat32()
}

// addBytes does row[x] += above[x].
func addBytes(row, above []byte) {
	above = above[:len(row)]
	x := 0
	for ; x+32 <= len(row); x += 32 {
		archsimd.LoadUint8x32(row[x:]).Add(archsimd.LoadUint8x32(above[x:])).Store(row[x:])
	}
	archsimd.ClearAVXUpperBits()
	for ; x < len(row); x++ {
		row[x] += above[x]
	}
}

var countdown = func() (w [32]int8) {
	for i := range w {
		w[i] = int8(32 - i)
	}
	return w
}()

// adler is hash/adler32's Checksum, 32 bytes at a time.
func adler(p []byte) uint32 {
	const mod, most = 65521, 5536 // most: the longest multiple of 32 whose sums fit in 32 bits
	a, b := uint32(1), uint32(0)
	for len(p) >= 32 {
		n := min(len(p), most) &^ 31
		sum, before, weighted := adlerBlocks(p[:n])
		// Each byte counts once in a, and in b once for every byte from it to the end.
		b = uint32((uint64(b) + uint64(n)*uint64(a) + 32*uint64(before) + uint64(weighted)) % mod)
		a = (a + sum) % mod
		p = p[n:]
	}
	for _, v := range p {
		a += uint32(v)
		b += a
	}
	return b%mod<<16 | a%mod
}

// adlerBlocks returns the sum of all bytes, the sum of that sum as it was before each block of 32, and the sum
// of each byte times its distance to the end of its block.
//
//go:noinline
func adlerBlocks(p []byte) (sum, before, weighted uint32) {
	down, one, ones := archsimd.LoadInt8x32Array(&countdown), archsimd.BroadcastInt8x32(1), archsimd.BroadcastInt16x16(1)
	var s, t, u archsimd.Int32x8
	for x := 0; x+32 <= len(p); x += 32 {
		v := archsimd.LoadUint8x32(p[x:])
		t = t.Add(s)
		s = s.Add(v.DotProductPairsSaturated(one).DotProductPairs(ones))
		u = u.Add(v.DotProductPairsSaturated(down).DotProductPairs(ones))
	}
	var ss, tt, uu [8]int32
	s.StoreArray(&ss)
	t.StoreArray(&tt)
	u.StoreArray(&uu)
	archsimd.ClearAVXUpperBits()
	for i := range ss {
		sum, before, weighted = sum+uint32(ss[i]), before+uint32(tt[i]), weighted+uint32(uu[i])
	}
	return sum, before, weighted
}

// emit does out[x] = base + round(line[x] + bias) * mul, ties to even.
func emit(out, line []float32, bias, base, mul float32) {
	line = line[:len(out)]
	x, t, m, b, s := 0, archsimd.BroadcastFloat32x8(bias), archsimd.BroadcastFloat32x8(magic), archsimd.BroadcastFloat32x8(base), archsimd.BroadcastFloat32x8(mul)
	if len(out) >= 8 {
		from, to := &line[0], &out[0]
		for ; x+8 <= len(out); x += 8 {
			archsimd.LoadFloat32x8Array(eight(from, x)).Add(t).Add(m).Sub(m).MulAdd(s, b).StoreArray(eight(to, x))
		}
	}
	archsimd.ClearAVXUpperBits()
	for ; x < len(out); x++ {
		out[x] = base + (line[x]+bias+magic-magic)*mul
	}
}

// blend does out[x] = base + mul * the pixel between a[x] and b[x], sums with 11 bits of weight, at
// f/2048: OpenCV's order of shifts.
func blend(out []float32, a, b []int32, f int32, base, mul float32) {
	a, b = a[:len(out)], b[:len(out)]
	g := 2048 - f
	vf, vg, two := archsimd.BroadcastInt32x8(f), archsimd.BroadcastInt32x8(g), archsimd.BroadcastInt32x8(2)
	vb, vm := archsimd.BroadcastFloat32x8(base), archsimd.BroadcastFloat32x8(mul)
	x := 0
	for ; x+8 <= len(out); x += 8 {
		p := archsimd.LoadInt32x8(a[x:]).ShiftAllRight(4).Mul(vg).ShiftAllRight(16)
		q := archsimd.LoadInt32x8(b[x:]).ShiftAllRight(4).Mul(vf).ShiftAllRight(16)
		p.Add(q).Add(two).ShiftAllRight(2).ConvertToFloat32().MulAdd(vm, vb).Store(out[x:])
	}
	archsimd.ClearAVXUpperBits()
	for ; x < len(out); x++ {
		out[x] = base + float32(((a[x]>>4)*g>>16+(b[x]>>4)*f>>16+2)>>2)*mul
	}
}

// expSum is the sum of exp(v-top) for a row whose largest value is top; relative error under 1e-4.
func expSum(row []float32, top float32) float64 {
	whole := len(row) &^ 15
	total := expSum16(row[:whole], top)
	if whole < len(row) {
		// The rest goes through the same code, filled up with values that add nothing visible.
		var rest [16]float32
		n := copy(rest[:], row[whole:])
		for i := n; i < 16; i++ {
			rest[i] = top - 18
		}
		total += expSum16(rest[:], top) - float64(16-n)*1.523e-8
	}
	return total
}

// expSum16 is expSum for a multiple of 16 values. On its own, so that no scalar is needed after the loop:
// Go would reload it inside the loop with an SSE instruction, and each turn would pay for the switch.
//
//go:noinline
func expSum16(row []float32, top float32) float64 {
	m, low, scale, round := archsimd.BroadcastFloat32x8(top), archsimd.BroadcastFloat32x8(-18), archsimd.BroadcastFloat32x8(1.442695), archsimd.BroadcastFloat32x8(magic)
	c5, c4, c3 := archsimd.BroadcastFloat32x8(0.0013333558), archsimd.BroadcastFloat32x8(0.009618129), archsimd.BroadcastFloat32x8(0.05550411)
	c2, c1, c0 := archsimd.BroadcastFloat32x8(0.2402265), archsimd.BroadcastFloat32x8(0.6931472), archsimd.BroadcastFloat32x8(1)
	var sum, more archsimd.Float32x8
	// exp(d) is 2^n * 2^f with n whole and f in -0.5..0.5; never under exp(-18).
	if len(row) == 0 {
		return 0
	}
	from := &row[0]
	for x := 0; x+16 <= len(row); x += 16 {
		a := archsimd.LoadFloat32x8Array(eight(from, x)).Sub(m).Max(low).Mul(scale)
		b := archsimd.LoadFloat32x8Array(eight(from, x+8)).Sub(m).Max(low).Mul(scale)
		an, bn := a.Add(round), b.Add(round)
		a, b = a.Sub(an.Sub(round)), b.Sub(bn.Sub(round))
		p := c5.MulAdd(a, c4).MulAdd(a, c3).MulAdd(a, c2).MulAdd(a, c1).MulAdd(a, c0)
		q := c5.MulAdd(b, c4).MulAdd(b, c3).MulAdd(b, c2).MulAdd(b, c1).MulAdd(b, c0)
		sum = sum.Add(p.AsInt32x8().Add(an.AsInt32x8().ShiftAllLeft(23)).AsFloat32x8())
		more = more.Add(q.AsInt32x8().Add(bn.AsInt32x8().ShiftAllLeft(23)).AsFloat32x8())
	}
	var lanes [8]float32
	sum.Add(more).StoreArray(&lanes)
	archsimd.ClearAVXUpperBits()
	total := 0.0
	for _, v := range lanes {
		total += float64(v)
	}
	return total
}

// tap is where weight t of output pixel x is, for taps: pixels 0 and 4 of each eight side by side, then
// 1 and 5, and so on.
func tap(x, t int) int { return x/8*32 + (x%4*2+x%8/4)*4 + t }

// taps does line[x] = the sum of acc[at[x]+t] * weights[tap(x, t)] for four taps, added to line[x] when more.
// The number of output pixels is a multiple of eight. The caller makes sure that acc goes on for eight floats
// from every place in at.
// Go has no gather, so each output pixel loads its four neighbours at once instead.
func taps(line, acc []float32, at []int32, weights []float32, more bool) {
	if len(line) == 0 {
		return
	}
	out, sum, places, w := &line[0], &acc[0], &at[:len(line)][0], &weights[:4*len(line)][0]
	for x := 0; x+8 <= len(line); x += 8 {
		i := eight(places, x)
		a := two(sum, i[0], i[4]).Mul(archsimd.LoadFloat32x8Array(eight(w, 4*x)))
		b := two(sum, i[1], i[5]).Mul(archsimd.LoadFloat32x8Array(eight(w, 4*x+8)))
		c := two(sum, i[2], i[6]).Mul(archsimd.LoadFloat32x8Array(eight(w, 4*x+16)))
		d := two(sum, i[3], i[7]).Mul(archsimd.LoadFloat32x8Array(eight(w, 4*x+24)))
		v := a.ConcatAddPairsGrouped(b).ConcatAddPairsGrouped(c.ConcatAddPairsGrouped(d))
		if more {
			v = v.Add(archsimd.LoadFloat32x8Array(eight(out, x)))
		}
		v.StoreArray(eight(out, x))
	}
	archsimd.ClearAVXUpperBits()
}

// two is the four floats at acc[i] and the four at acc[j]. It reads eight from the first place.
func two(acc *float32, i, j int32) archsimd.Float32x8 {
	return archsimd.LoadFloat32x8Array(eight(acc, int(i))).SetHi(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Pointer(eight(acc, int(j))))))
}
