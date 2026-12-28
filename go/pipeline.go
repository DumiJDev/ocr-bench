package main

import (
	"strconv"
	"time"
)

const (
	minHeight    = 9.0
	targetHeight = 12.0
	maxDetSide   = 2048
	minLines     = 8
)

type pipeline struct {
	vocab *vocab
	ort   *runtime
}

// run reads one page: PNG bytes in (overwritten), the JSON response out.
func (p *pipeline) run(k *worker, body []byte) ([]byte, error) {
	start := time.Now()
	if err := k.decodePNG(body); err != nil {
		return nil, err
	}
	decode := time.Since(start)
	var pre, infer time.Duration
	var scale float64
	var out result
	for side := p.vocab.longSide; ; {
		t := time.Now()
		var h, w int
		h, w, scale = detectorInput(k, side)
		t1 := time.Now()
		err := p.ort.det(k.tensor.floats(h*w), h, w, &out)
		infer += time.Since(t1)
		pre += t1.Sub(t)
		if err != nil {
			out.release()
			return nil, err
		}
		k.decode(out.floats(0, 3*out.d1*out.d2), out.d1, out.d2)
		out.release()
		finer := 0
		if side == p.vocab.longSide {
			finer = k.finerSide(side)
		}
		if finer <= side {
			break
		}
		side = finer
	}
	k.toPage(scale)
	readingOrder(k.boxes)

	k.cropWidths = sized(k.cropWidths, len(k.boxes))
	for i := range k.boxes {
		k.cropWidths[i] = cropWidth(&k.boxes[i])
	}
	k.batches(k.cropWidths)
	k.ids = k.ids[:0]
	k.lines = sized(k.lines, len(k.boxes))
	from := 0
	for _, end := range k.batchEnd {
		t := time.Now()
		batch := k.byWidth[from:end]
		from = end
		w := roundUp(max(k.cropWidths[batch[len(batch)-1]], minBatchWidth), widthMultiple)
		plane := cropHeight * w
		x, widths := k.tensor.floats(len(batch)*plane), k.widths.int64s(len(batch))
		for i, line := range batch {
			k.crop(&k.boxes[line], x[i*plane:][:plane], w)
			widths[i] = int64(k.cropWidths[line])
		}
		t1 := time.Now()
		err := p.ort.rec(x, widths, w, &out)
		infer += time.Since(t1)
		pre += t1.Sub(t)
		if err != nil {
			out.release()
			return nil, err
		}
		b, steps, classes := len(batch), out.d1, out.d2
		ids, lengths, logits := out.int64s(0, b*steps), out.int64s(1, b), out.floats(2, b*steps*classes)
		for i, line := range batch {
			first := len(k.ids)
			var conf float64
			k.ids, conf = greedy(k.ids, ids[i*steps:][:lengths[i]], logits[i*steps*classes:], classes)
			k.lines[line] = lineText{first, len(k.ids), conf}
		}
		out.release()
	}
	return p.write(k, start, decode, pre, infer), nil
}

// finerSide is the side for a second pass when the page's lines are too small for the first, else 0.
func (k *worker) finerSide(side int) int {
	if len(k.boxes) < minLines {
		return 0
	}
	height := k.medianHeight()
	if height >= minHeight {
		return 0
	}
	return int(min(maxDetSide, float64(side)*targetHeight/max(height, 1))) / 32 * 32
}

func (p *pipeline) write(k *worker, start time.Time, decode, pre, infer time.Duration) []byte {
	o := make([]byte, 0, 256+len(k.boxes)*96+len(k.ids)*2)
	o = append(o, `{"lines":[`...)
	for i := range k.boxes {
		if i > 0 {
			o = append(o, ',')
		}
		o = append(o, `{"text":"`...)
		o = p.vocab.write(o, k.ids[k.lines[i].from:k.lines[i].to])
		o = append(o, `","box":[`...)
		for j, v := range k.boxes[i][:4] {
			if j > 0 {
				o = append(o, ',')
			}
			o = strconv.AppendFloat(o, float64(v), 'f', 3, 64)
		}
		o = append(o, `],"score":`...)
		o = strconv.AppendFloat(o, k.lines[i].conf, 'f', 5, 64)
		o = append(o, '}')
	}
	total := time.Since(start)
	us := func(name string, d time.Duration) {
		o = append(o, name...)
		o = strconv.AppendInt(o, d.Microseconds(), 10)
	}
	us(`],"timing":{"decode_us":`, decode)
	us(`,"pre_us":`, pre)
	us(`,"infer_us":`, infer)
	us(`,"post_us":`, total-decode-pre-infer)
	us(`,"total_us":`, total)
	return append(o, "}}"...)
}
