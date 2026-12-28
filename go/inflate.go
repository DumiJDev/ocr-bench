package main

import (
	"encoding/binary"
	"math/bits"
)

const (
	litBits, distBits = 11, 9
	// An entry is value<<16 | extra bits<<8 | kind | code length (low 4 bits); 0 is an unused code.
	kindLiteral, kindEnd, kindLink, kindCopy = 0x10, 0x20, 0x40, 0x80
)

var (
	lengthCodes [288]uint32
	distCodes   [32]uint32
	codeOrder   = [19]byte{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}
)

func init() {
	for i := range uint32(256) {
		lengthCodes[i] = i<<16 | kindLiteral
	}
	lengthCodes[256] = kindEnd
	n := uint32(3)
	for i := range uint32(28) {
		e := uint32(0)
		if i >= 8 {
			e = i/4 - 1
		}
		lengthCodes[257+i] = n<<16 | e<<8 | kindCopy
		n += 1 << e
	}
	lengthCodes[285] = 258<<16 | kindCopy
	d := uint32(1)
	for i := range uint32(30) {
		e := uint32(0)
		if i >= 4 {
			e = i/2 - 1
		}
		distCodes[i] = d<<16 | e<<8 | kindCopy
		d += 1 << e
	}
}

// inflater is a one-shot zlib decoder for data whose size is known, which is what a PNG holds.
// Knowing both ends lets the main loop refill 64 bits at a time and check the bounds once per turn.
type inflater struct {
	// Main table plus second-level tables. Each of those serves at least two codes, so 286 and 30 symbols
	// make at most 143 and 15 of them, of 16 and 64 entries.
	lit   [1<<litBits + 143*16]uint32
	dist  [1<<distBits + 15*64]uint32
	pre   [1 << 7]uint32
	lens  [288 + 32]byte
	in    []byte
	at    int
	bits  uint64
	have  int
	fixed bool
}

// run decodes z into exactly len(out) bytes; false when the data is bad.
func (f *inflater) run(z, out []byte) bool {
	if len(z) < 6 || z[0]&15 != 8 || z[0]>>4 > 7 || (uint(z[0])<<8|uint(z[1]))%31 != 0 || z[1]&32 != 0 {
		return false
	}
	f.in, f.at, f.bits, f.have, f.fixed = z, 2, 0, 0, false
	defer func() { f.in = nil }()
	o := 0
	for last := false; !last; {
		f.refill()
		last = f.bits&1 != 0
		kind := f.bits >> 1 & 3
		if !f.drop(3) {
			return false
		}
		switch kind {
		case 0:
			o = f.stored(out, o)
		case 1:
			f.fixedTables()
			o = f.block(out, o)
		case 2:
			if !f.dynamicTables() {
				return false
			}
			o = f.block(out, o)
		default:
			return false
		}
		if o < 0 {
			return false
		}
	}
	// Back to whole bytes, then the checksum.
	at := f.at - f.have>>3
	return o == len(out) && len(z)-at >= 4 && binary.BigEndian.Uint32(z[at:]) == adler(out)
}

// refill leaves at least 56 bits in the buffer, or all there are.
func (f *inflater) refill() {
	for f.have <= 56 && f.at < len(f.in) {
		f.bits |= uint64(f.in[f.at]) << f.have
		f.at++
		f.have += 8
	}
}

func (f *inflater) drop(n int) bool {
	f.bits >>= n
	f.have -= n
	return f.have >= 0
}

func (f *inflater) stored(out []byte, o int) int {
	f.drop(f.have & 7)
	at := f.at - f.have>>3
	f.bits, f.have = 0, 0
	if len(f.in)-at < 4 {
		return -1
	}
	n, check := binary.LittleEndian.Uint16(f.in[at:]), binary.LittleEndian.Uint16(f.in[at+2:])
	at += 4
	if n != ^check || int(n) > len(f.in)-at || int(n) > len(out)-o {
		return -1
	}
	copy(out[o:], f.in[at:at+int(n)])
	f.at = at + int(n)
	return o + int(n)
}

func (f *inflater) fixedTables() {
	if f.fixed {
		return
	}
	for i := range 288 {
		switch {
		case i < 144:
			f.lens[i] = 8
		case i < 256:
			f.lens[i] = 9
		case i < 280:
			f.lens[i] = 7
		default:
			f.lens[i] = 8
		}
	}
	buildTable(f.lit[:], litBits, f.lens[:288], lengthCodes[:])
	fill(f.lens[:32], 5)
	buildTable(f.dist[:], distBits, f.lens[:32], distCodes[:])
	f.fixed = true
}

func (f *inflater) dynamicTables() bool {
	f.fixed = false
	f.refill()
	nLit, nDist, nPre := int(f.bits&31)+257, int(f.bits>>5&31)+1, int(f.bits>>10&15)+4
	if !f.drop(14) || nLit > 286 || nDist > 30 {
		return false
	}
	clear(f.lens[:19])
	for _, c := range codeOrder[:nPre] {
		f.refill()
		f.lens[c] = byte(f.bits & 7)
		if !f.drop(3) {
			return false
		}
	}
	if !buildTable(f.pre[:], 7, f.lens[:19], nil) {
		return false
	}
	lens := f.lens[:nLit+nDist]
	for i := 0; i < len(lens); {
		f.refill()
		e := f.pre[f.bits&127]
		if e == 0 || !f.drop(int(e&15)) {
			return false
		}
		sym := e >> 16
		if sym < 16 {
			lens[i] = byte(sym)
			i++
			continue
		}
		extra, n, v := 7, 11, byte(0)
		switch sym {
		case 16:
			if i == 0 {
				return false
			}
			extra, n, v = 2, 3, lens[i-1]
		case 17:
			extra, n = 3, 3
		}
		n += int(f.bits & (1<<extra - 1))
		if !f.drop(extra) || i+n > len(lens) {
			return false
		}
		fill(lens[i:i+n], v)
		i += n
	}
	return lens[256] != 0 && buildTable(f.lit[:], litBits, lens[:nLit], lengthCodes[:]) && buildTable(f.dist[:], distBits, lens[nLit:], distCodes[:])
}

// buildTable fills a decoding table from code lengths; false when they make no valid code.
// Without symbols, each code stands for its own number.
func buildTable(table []uint32, width int, lens []byte, symbols []uint32) bool {
	var count, next [16]int
	for _, l := range lens {
		count[l]++
	}
	count[0] = 0
	left, used, longest := 1, 0, 0
	for l := 1; l < 16; l++ {
		left = left<<1 - count[l]
		if left < 0 {
			return false
		}
		used += count[l]
		if count[l] > 0 {
			longest = l
		}
	}
	// As zlib: an incomplete code is only good when it is a single 1-bit code, or no distance at all.
	if left > 0 && (symbols == nil || used > 1 || used == 1 && longest != 1 || used == 0 && len(symbols) == len(lengthCodes)) {
		return false
	}
	size := 1 << width
	free, code := size, 0
	clear(table[:size])
	for l := 1; l < 16; l++ {
		code = (code + count[l-1]) << 1
		next[l] = code
	}
	for l := 1; l <= longest; l++ {
		if count[l] == 0 {
			continue
		}
		for i, li := range lens {
			if int(li) != l {
				continue
			}
			rev := int(bits.Reverse16(uint16(next[l])) >> (16 - l))
			next[l]++
			entry := uint32(i)<<16 | uint32(l)
			if symbols != nil {
				if entry = symbols[i]; entry != 0 {
					entry |= uint32(l)
				}
			}
			if l <= width {
				for j := rev; j < size; j += 1 << l {
					table[j] = entry
				}
				continue
			}
			// Second level: one table per main-table slot, sized for the longest code.
			slot, sub := rev&(size-1), longest-width
			if table[slot] == 0 {
				table[slot] = uint32(free)<<16 | uint32(sub)<<8 | kindLink | uint32(width)
				clear(table[free : free+1<<sub])
				free += 1 << sub
			}
			if entry != 0 {
				entry -= uint32(width)
			}
			second := table[table[slot]>>16:][:1<<sub]
			for j := rev >> width; j < len(second); j += 1 << (l - width) {
				second[j] = entry
			}
		}
	}
	return true
}

// block decodes one block's symbols to out[o:]; returns the new end, or -1 when the data is bad.
func (f *inflater) block(out []byte, o int) int {
	in, at, buf, have := f.in, f.at, f.bits, uint(f.have)
	lit, dist := &f.lit, &f.dist
	// Fast: both refills of a turn can read 8 bytes, and the longest match plus 8 spare bytes fits.
	inSafe, outSafe := len(in)-16, len(out)-258-8
	for at <= inSafe && o <= outSafe {
		buf |= binary.LittleEndian.Uint64(in[at:]) << (have & 63)
		at += int((63 - have) >> 3)
		have |= 56
		e := lit[buf&(1<<litBits-1)]
		// Up to three literals per refill: 3 x 11 bits.
		if e&kindLiteral != 0 {
			buf >>= e & 15
			have -= uint(e & 15)
			out[o] = byte(e >> 16)
			o++
			e = lit[buf&(1<<litBits-1)]
			if e&kindLiteral != 0 {
				buf >>= e & 15
				have -= uint(e & 15)
				out[o] = byte(e >> 16)
				o++
				e = lit[buf&(1<<litBits-1)]
				if e&kindLiteral != 0 {
					buf >>= e & 15
					have -= uint(e & 15)
					out[o] = byte(e >> 16)
					o++
					continue
				}
			}
			buf |= binary.LittleEndian.Uint64(in[at:]) << (have & 63)
			at += int((63 - have) >> 3)
			have |= 56
		}
		if e&kindLink != 0 {
			buf >>= litBits
			have -= litBits
			e = lit[int(e>>16)+int(buf&(1<<(e>>8&15)-1))]
		}
		buf >>= e & 15
		have -= uint(e & 15)
		if e&kindLiteral != 0 {
			out[o] = byte(e >> 16)
			o++
			continue
		}
		if e&kindCopy == 0 {
			f.at, f.bits, f.have = at, buf&(1<<have-1), int(have)
			if e == 0 {
				return -1
			}
			return o
		}
		extra := e >> 8 & 15
		n := int(e>>16) + int(buf&(1<<extra-1))
		buf >>= extra
		have -= uint(extra)
		d := dist[buf&(1<<distBits-1)]
		if d&kindLink != 0 {
			buf >>= distBits
			have -= distBits
			d = dist[int(d>>16)+int(buf&(1<<(d>>8&15)-1))]
		}
		if d == 0 {
			return -1
		}
		buf >>= d & 15
		have -= uint(d & 15)
		extra = d >> 8 & 15
		back := int(d>>16) + int(buf&(1<<extra-1))
		buf >>= extra
		have -= uint(extra)
		if back > o {
			return -1
		}
		switch end := o + n; {
		case back >= 8:
			for from := o - back; o < end; o, from = o+8, from+8 {
				binary.LittleEndian.PutUint64(out[o:], binary.LittleEndian.Uint64(out[from:]))
			}
			o = end
		case back == 1:
			for same := uint64(out[o-1]) * 0x0101010101010101; o < end; o += 8 {
				binary.LittleEndian.PutUint64(out[o:], same)
			}
			o = end
		default:
			for ; o < end; o++ {
				out[o] = out[o-back]
			}
		}
	}
	f.at, f.bits, f.have = at, buf&(1<<have-1), int(have)
	return f.tail(out, o)
}

// tail does the same a symbol at a time with every check: near the end of the input or output.
func (f *inflater) tail(out []byte, o int) int {
	for {
		f.refill()
		e := f.lit[f.bits&(1<<litBits-1)]
		if e&kindLink != 0 && f.drop(litBits) {
			e = f.lit[int(e>>16)+int(f.bits&(1<<(e>>8&15)-1))]
		}
		if e == 0 || !f.drop(int(e&15)) {
			return -1
		}
		if e&kindLiteral != 0 {
			if o == len(out) {
				return -1
			}
			out[o] = byte(e >> 16)
			o++
			continue
		}
		if e&kindCopy == 0 {
			return o
		}
		extra := int(e >> 8 & 15)
		n := int(e>>16) + int(f.bits&(1<<extra-1))
		if !f.drop(extra) {
			return -1
		}
		f.refill()
		d := f.dist[f.bits&(1<<distBits-1)]
		if d&kindLink != 0 && f.drop(distBits) {
			d = f.dist[int(d>>16)+int(f.bits&(1<<(d>>8&15)-1))]
		}
		if d == 0 || !f.drop(int(d&15)) {
			return -1
		}
		extra = int(d >> 8 & 15)
		back := int(d>>16) + int(f.bits&(1<<extra-1))
		if !f.drop(extra) || back > o || n > len(out)-o {
			return -1
		}
		for end := o + n; o < end; o++ {
			out[o] = out[o-back]
		}
	}
}
