package main

const minConf = 0.5

// greedy appends to out the ids that are neither blank nor a repeat (none when the line is too
// uncertain), and returns the mean probability of those steps.
func greedy(out []int32, ids []int64, logits []float32, classes int) ([]int32, float64) {
	start, before, sum := len(out), int64(0), 0.0
	for t, id := range ids {
		if id != 0 && id != before {
			row := logits[t*classes:][:classes]
			sum += 1 / expSum(row, row[id]) // the ids are the best classes, so row[id] is the largest
			out = append(out, int32(id))
		}
		before = id
	}
	conf := 0.0
	if kept := len(out) - start; kept > 0 {
		conf = sum / float64(kept)
	}
	if conf < minConf {
		out = out[:start]
	}
	return out, conf
}
