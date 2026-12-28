package main

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"
)

// TestOwn times this language's own work, stage by stage, without the models: best of many, in ms
// per page. See tools/own.sh.
func TestOwn(t *testing.T) {
	if os.Getenv("OWN") == "" {
		t.Skip("set OWN=1")
	}
	best := func(f func()) float64 {
		b := time.Hour
		for end, i := time.Now().Add(1500*time.Millisecond), 0; i < 10 || time.Now().Before(end); i++ {
			s := time.Now()
			f()
			b = min(b, time.Since(s))
		}
		return float64(b.Microseconds()) / 1000
	}
	raw, _ := os.ReadFile("../corpus/golden.json")
	var golden map[string]struct{ Lines []struct{ Box []float32 } }
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"006-dense.png", "007-dense.png"} {
		png, _ := os.ReadFile("../corpus/" + name)
		k, body := newWorker(), make([]byte, len(png))
		// decodePNG overwrites its input, so each run gets a fresh copy, as each request does.
		decode := func() {
			copy(body, png)
			if err := k.decodePNG(body); err != nil {
				t.Fatal(err)
			}
		}
		decode()
		w := 0
		for _, l := range golden[name].Lines {
			var b box
			copy(b[:], l.Box)
			k.boxes, w = append(k.boxes, b), max(w, cropWidth(&b))
		}
		const classes = 1698
		steps, seed := 60*len(k.boxes), uint32(1)
		dst, ids, logits := make([]float32, cropHeight*w), make([]int64, steps), make([]float32, steps*classes)
		for s := range ids {
			ids[s] = int64(1 + s%(classes-1))
			for c := range classes {
				seed = seed*1664525 + 1013904223
				logits[s*classes+c] = float32(seed>>20)/4096*12 - 8
			}
			logits[s*classes+int(ids[s])] = 12
		}
		out := make([]int32, 0, steps)
		fmt.Printf("%s  decode %6.2f  input %6.2f  crops %6.2f  ctc %6.2f\n", name, best(decode),
			best(func() { detectorInput(k, 1024) }), best(func() {
				for i := range k.boxes {
					k.crop(&k.boxes[i], dst, w)
				}
			}), best(func() { greedy(out, ids, logits, classes) }))
	}
}
