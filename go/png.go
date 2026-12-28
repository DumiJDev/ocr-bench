package main

import (
	"encoding/binary"
	"hash/crc32"
)

const (
	maxPixels = 50_000_000
	maxSide   = 32_768
)

// badImage says why the body is not a PNG this service reads: HTTP 400.
type badImage string

func (e badImage) Error() string { return string(e) }

// chunk returns the type and data of the PNG chunk at b[at:], and where the next one starts.
func chunk(b []byte, at int) (string, []byte, int, error) {
	if at+12 > len(b) {
		return "", nil, 0, badImage("truncated")
	}
	n := int(binary.BigEndian.Uint32(b[at:]))
	end := at + 12 + n
	if end > len(b) {
		return "", nil, 0, badImage("truncated")
	}
	if crc32.ChecksumIEEE(b[at+4:end-4]) != binary.BigEndian.Uint32(b[end-4:]) {
		return "", nil, 0, badImage("bad checksum")
	}
	return string(b[at+4 : at+8]), b[at+8 : end-4], end, nil
}

// decodePNG reads an 8-bit grayscale, non-interlaced PNG into k.gray, k.w and k.h.
// It overwrites b, joining the pixel data chunks in place.
func (k *worker) decodePNG(b []byte) error {
	if len(b) < 33 || string(b[:8]) != "\x89PNG\r\n\x1a\n" {
		return badImage("not a PNG")
	}
	kind, head, at, err := chunk(b, 8)
	if err != nil {
		return err
	}
	if kind != "IHDR" || len(head) != 13 {
		return badImage("not a PNG")
	}
	w, h := int(binary.BigEndian.Uint32(head)), int(binary.BigEndian.Uint32(head[4:]))
	if w == 0 || h == 0 || w > maxSide || h > maxSide || w*h > maxPixels {
		return badImage("bad dimensions")
	}
	if string(head[8:]) != "\x08\x00\x00\x00\x00" {
		return badImage("only 8-bit grayscale, non-interlaced")
	}
	n := 0
	for {
		kind, data, next, err := chunk(b, at)
		if err != nil {
			return err
		}
		if kind == "IEND" {
			break
		}
		if kind == "IDAT" {
			n += copy(b[n:], data)
		}
		at = next
	}
	// The filtered rows are one byte longer than the pixels, which then move up in place.
	gray := k.gray.bytes((w + 1) * h)
	if !k.inflate.run(b[:n], gray) {
		return badImage("corrupt pixel data")
	}
	k.w, k.h = w, h
	above := make([]byte, w)
	for y := range h {
		filter, row := gray[y*(w+1)], gray[y*w:][:w]
		copy(row, gray[y*(w+1)+1:])
		if !unfilter(filter, row, above) {
			return badImage("bad filter")
		}
		above = row
	}
	return nil
}

// unfilter undoes the filter of one row in place.
func unfilter(filter byte, row, above []byte) bool {
	above = above[:len(row)]
	switch filter {
	case 0:
	case 1:
		var a byte
		for x := range row {
			a += row[x]
			row[x] = a
		}
	case 2:
		addBytes(row, above)
	case 3:
		a := 0
		for x := range row {
			a = (int(row[x]) + (a+int(above[x]))>>1) & 255
			row[x] = byte(a)
		}
	case 4:
		var a, c int32
		for x := range row {
			up := int32(above[x])
			pa, pb := up-c, a-c
			pc := abs(pa + pb)
			pa, pb = abs(pa), abs(pb)
			p := a
			if pb < pa {
				p = up
			}
			if pc < min(pa, pb) {
				p = c
			}
			a = (int32(row[x]) + p) & 255
			row[x] = byte(a)
			c = up
		}
	default:
		return false
	}
	return true
}

func abs(v int32) int32 {
	s := v >> 31
	return (v ^ s) - s
}
