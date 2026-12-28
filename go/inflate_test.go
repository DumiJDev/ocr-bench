package main

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"hash/adler32"
	"io"
	"math/rand"
	"testing"
)

func deflate(d []byte, level int) []byte {
	var b bytes.Buffer
	w, _ := zlib.NewWriterLevel(&b, level)
	w.Write(d)
	w.Close()
	return b.Bytes()
}

func samples() [][]byte {
	r := rand.New(rand.NewSource(5))
	noise, white, few, text := make([]byte, 70_000), make([]byte, 200_000), make([]byte, 50_000), make([]byte, 90_000)
	r.Read(noise)
	for i := range few {
		few[i] = byte(int8(r.NormFloat64() * 3))
	}
	for i := range text {
		if i > 5000 && r.Intn(50) > 0 {
			text[i] = text[i-1-i%4999]
		} else {
			text[i] = byte(r.Intn(40))
		}
	}
	return [][]byte{{}, {7}, {1, 2, 3}, noise, white, few, text}
}

func TestInflateAgreesWithZlib(t *testing.T) {
	var f inflater
	for _, d := range samples() {
		for level := zlib.HuffmanOnly; level <= 9; level++ {
			out := make([]byte, len(d))
			if !f.run(deflate(d, level), out) || !bytes.Equal(out, d) {
				t.Errorf("%d bytes, level %d", len(d), level)
			}
		}
	}
}

func TestInflateRefusesTruncatedInputAndWrongSize(t *testing.T) {
	var f inflater
	d := samples()[6]
	z := deflate(d, 6)
	for cut := 0; cut < len(z)-4; cut += 1 + cut/7 {
		if f.run(z[:cut:cut], make([]byte, len(d))) {
			t.Errorf("accepted a cut to %d", cut)
		}
	}
	if f.run(z, make([]byte, len(d)+1)) || f.run(z, make([]byte, len(d)-1)) {
		t.Error("accepted a wrong size")
	}
}

// Broken streams must be refused or decoded as compress/zlib does.
func TestInflateSurvivesCorruption(t *testing.T) {
	var f inflater
	r := rand.New(rand.NewSource(9))
	for _, d := range samples() {
		for range 400 {
			z := deflate(d, 1+r.Intn(9))
			for range 1 + r.Intn(3) {
				z[r.Intn(min(len(z), 400))] ^= 1 << r.Intn(8)
			}
			var want []byte
			zr, err := zlib.NewReader(bytes.NewReader(z))
			if err == nil {
				want, err = io.ReadAll(zr)
			}
			ok, out := err == nil && len(want) == len(d), make([]byte, len(d))
			if got := f.run(z, out); got != ok || ok && !bytes.Equal(out, want) {
				t.Fatalf("zlib says %v (%v), we say %v", ok, err, got)
			}
		}
	}
}

type bitWriter struct {
	out  []byte
	held byte
	n    int
}

func (b *bitWriter) put(v, bits int) {
	for i := range bits {
		b.held |= byte(v>>i&1) << b.n
		if b.n++; b.n == 8 {
			b.out, b.held, b.n = append(b.out, b.held), 0, 0
		}
	}
}

// code writes a Huffman code, from its highest bit.
func (b *bitWriter) code(v, bits int) {
	for i := bits - 1; i >= 0; i-- {
		b.put(v>>i&1, 1)
	}
}

// A legal code can put 136 of the 2048 main-table slots on a second level, which no usual encoder does.
func TestInflateReadsCodesWithManyLongPrefixes(t *testing.T) {
	const prefixes = 136
	var lens []int
	for l := 1; l <= 11; l++ {
		if (2048-prefixes)&(1<<(11-l)) != 0 {
			lens = append(lens, l)
		}
	}
	for range 2 * (prefixes - 1) {
		lens = append(lens, 12)
	}
	lens = append(lens, 12, 13, 14, 15, 15)
	for len(lens) < 286 {
		lens = append(lens, 0)
	}
	codes, code := make([]int, 286), 0
	for l := 1; l <= 15; l++ {
		for i, li := range lens {
			if li == l {
				codes[i] = code
				code++
			}
		}
		code <<= 1
	}
	var b bitWriter
	b.put(0x0178, 16)
	b.put(1|2<<1, 3) // the last block, dynamic
	b.put(286-257, 5)
	b.put(0, 5)
	b.put(19-4, 4)
	for _, c := range codeOrder {
		if c < 16 {
			b.put(4, 3)
		} else {
			b.put(0, 3)
		}
	}
	for _, l := range lens {
		b.code(l, 4)
	}
	b.code(1, 4)
	want := make([]byte, 1024)
	for i := range want {
		want[i] = byte(i * 7)
		b.code(codes[want[i]], lens[want[i]])
	}
	b.code(codes[256], lens[256])
	b.put(0, (8-b.n)&7)
	z := binary.BigEndian.AppendUint32(b.out, adler32.Checksum(want))
	r, err := zlib.NewReader(bytes.NewReader(z))
	if err != nil {
		t.Fatal(err)
	}
	if got, err := io.ReadAll(r); err != nil || !bytes.Equal(got, want) {
		t.Fatalf("compress/zlib does not read it: %v", err)
	}
	var f inflater
	if out := make([]byte, len(want)); !f.run(z, out) || !bytes.Equal(out, want) {
		t.Error("refused or wrong")
	}
}

func TestAdlerAgreesWithTheLibrary(t *testing.T) {
	b := make([]byte, 40_000)
	for i := range b {
		b[i] = 255 // the largest sums
	}
	r := rand.New(rand.NewSource(3))
	for _, n := range []int{0, 1, 31, 32, 33, 5535, 5536, 5537, 5552, 11072, 40_000} {
		if got, want := adler(b[:n]), adler32.Checksum(b[:n]); got != want {
			t.Errorf("%d bytes of 255: %08x, want %08x", n, got, want)
		}
		noise := make([]byte, n)
		r.Read(noise)
		if got, want := adler(noise), adler32.Checksum(noise); got != want {
			t.Errorf("%d random bytes: %08x, want %08x", n, got, want)
		}
	}
}
