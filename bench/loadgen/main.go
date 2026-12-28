// Closed-loop load generator: c clients, each sending its next page when the last one is answered.
// After the warm-up it measures whole passes over the corpus, so that every service is timed on the same
// pages whatever its speed, and it keeps all clients busy until the last measured page is answered.
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"io"
	"log"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

type page struct {
	name string
	png  []byte
}

type spread struct {
	P50 float64 `json:"p50"`
	P95 float64 `json:"p95"`
}

type report struct {
	OK      int     `json:"ok"`
	Errors  int     `json:"errors"`
	Seconds float64 `json:"seconds"`
	RPS     float64 `json:"rps"`
	P50     float64 `json:"p50_ms"`
	P95     float64 `json:"p95_ms"`
	P99     float64 `json:"p99_ms"`
	// Service times in microseconds; own is everything but the model calls.
	Own    spread `json:"own_us"`
	Infer  spread `json:"infer_us"`
	Decode spread `json:"decode_us"`
	Pre    spread `json:"pre_us"`
	Post   spread `json:"post_us"`
}

type timing struct {
	Decode, Pre, Infer, Post, Total float64
}

// percentile is the nearest-rank percentile of v.
func percentile(v []float64, p float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := slices.Sorted(slices.Values(v))
	return s[max(0, int(math.Ceil(p/100*float64(len(s))))-1)]
}

func ask(c *http.Client, url string, p page) (timing, bool) {
	r, err := c.Post(url+"/ocr", "image/png", bytes.NewReader(p.png))
	if err != nil {
		return timing{}, false
	}
	defer r.Body.Close()
	var a struct {
		Timing *struct {
			Decode float64 `json:"decode_us"`
			Pre    float64 `json:"pre_us"`
			Infer  float64 `json:"infer_us"`
			Post   float64 `json:"post_us"`
			Total  float64 `json:"total_us"`
		} `json:"timing"`
	}
	body, err := io.ReadAll(r.Body)
	if err != nil || r.StatusCode != http.StatusOK || json.Unmarshal(body, &a) != nil || a.Timing == nil {
		return timing{}, false
	}
	return timing(*a.Timing), true
}

// measure times passes x len(pages) pages, shuffled by seed.
func measure(url string, pages []page, clients int, warmup time.Duration, passes int, seed uint64) report {
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: clients}, Timeout: time.Minute}
	random := rand.New(rand.NewPCG(seed, 2))
	var order []int
	for range passes {
		order = append(order, random.Perm(len(pages))...)
	}
	var warm, next, answered atomic.Int64
	var mu sync.Mutex
	var latency []float64
	var times []timing
	errors, busy := 0, 0.0
	begin := time.Now().Add(warmup)
	var wg sync.WaitGroup
	for range clients {
		wg.Go(func() {
			for answered.Load() < int64(len(order)) {
				if time.Now().Before(begin) {
					ask(client, url, pages[order[int(warm.Add(1)-1)%len(order)]])
					continue
				}
				i := int(next.Add(1) - 1)
				t := time.Now()
				got, ok := ask(client, url, pages[order[i%len(order)]])
				ms := float64(time.Since(t).Microseconds()) / 1000
				if i >= len(order) {
					continue // only here to keep the load up for the others
				}
				mu.Lock()
				busy += ms / 1000
				if ok {
					latency = append(latency, ms)
					times = append(times, got)
				} else {
					errors++
				}
				mu.Unlock()
				answered.Add(1)
			}
		})
	}
	wg.Wait()
	// Clients never wait between pages, so the time the measured pages took is their total latency
	// shared by the clients. No page is cut by the edge of a time window.
	seconds := busy / float64(clients)
	of := func(f func(timing) float64) spread {
		v := make([]float64, len(times))
		for i, t := range times {
			v[i] = f(t)
		}
		return spread{percentile(v, 50), percentile(v, 95)}
	}
	return report{
		OK: len(latency), Errors: errors, Seconds: seconds, RPS: float64(len(latency)) / seconds,
		P50: percentile(latency, 50), P95: percentile(latency, 95), P99: percentile(latency, 99),
		Own:    of(func(t timing) float64 { return t.Total - t.Infer }),
		Infer:  of(func(t timing) float64 { return t.Infer }),
		Decode: of(func(t timing) float64 { return t.Decode }),
		Pre:    of(func(t timing) float64 { return t.Pre }),
		Post:   of(func(t timing) float64 { return t.Post }),
	}
}

func main() {
	url := flag.String("url", "", "service address")
	corpus := flag.String("corpus", "/corpus", "folder of PNG pages")
	clients := flag.Int("c", 1, "clients")
	warmup := flag.Duration("warmup", 20*time.Second, "time before the measurement")
	passes := flag.Int("passes", 2, "passes over the corpus that are measured")
	seed := flag.Uint64("seed", 1, "order of the pages")
	flag.Parse()
	names, err := filepath.Glob(filepath.Join(*corpus, "*.png"))
	if err != nil || len(names) == 0 {
		log.Fatal("no pages in ", *corpus)
	}
	var pages []page
	for _, n := range names {
		b, err := os.ReadFile(n)
		if err != nil {
			log.Fatal(err)
		}
		pages = append(pages, page{filepath.Base(n), b})
	}
	json.NewEncoder(os.Stdout).Encode(measure(*url, pages, *clients, *warmup, *passes, *seed))
}
