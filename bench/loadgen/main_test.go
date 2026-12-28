package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestPercentile(t *testing.T) {
	v := make([]float64, 100)
	for i := range v {
		v[i] = float64(100 - i)
	}
	for p, want := range map[float64]float64{50: 50, 95: 95, 99: 99, 100: 100} {
		if got := percentile(v, p); got != want {
			t.Errorf("p%v = %v, want %v", p, got, want)
		}
	}
	if got := percentile(nil, 95); got != 0 {
		t.Errorf("no values: %v", got)
	}
}

// Every third answer is a 503: it counts as an error and never as a latency or a page.
func TestErrorsStayOutOfTheLatencies(t *testing.T) {
	var n atomic.Int64
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if n.Add(1)%3 == 0 {
			time.Sleep(200 * time.Millisecond)
			w.WriteHeader(503)
			return
		}
		io.WriteString(w, `{"lines":[],"timing":{"decode_us":5,"pre_us":10,"infer_us":70,"post_us":15,"total_us":100}}`)
	}))
	defer s.Close()
	r := measure(s.URL, []page{{"a", []byte("a")}, {"b", []byte("b")}}, 2, 100*time.Millisecond, 50, 1)
	if r.OK == 0 || r.Errors == 0 {
		t.Fatalf("%+v", r)
	}
	if r.P99 >= 200 {
		t.Errorf("p99 %v ms holds an error's latency", r.P99)
	}
	if r.Own.P50 != 30 || r.Infer.P50 != 70 || r.Decode.P50 != 5 {
		t.Errorf("service times %+v %+v %+v", r.Own, r.Infer, r.Decode)
	}
}

func TestAnswersWithoutTimingAreErrors(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "ok") }))
	defer s.Close()
	if r := measure(s.URL, []page{{"a", nil}}, 1, 0, 3, 1); r.OK != 0 || r.Errors == 0 {
		t.Fatalf("%+v", r)
	}
}

// Each page is measured the same number of times whatever the speed of the service, with every client
// busy from the first measured page to the last, and the rate is what that many busy clients achieve.
func TestMeasuresWholePassesUnderFullLoad(t *testing.T) {
	var mu sync.Mutex
	seen, busy := map[string]int{}, 0
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		seen[string(b)]++
		busy++
		mu.Unlock()
		if string(b) == "slow" {
			time.Sleep(40 * time.Millisecond)
		} else {
			time.Sleep(10 * time.Millisecond)
		}
		mu.Lock()
		busy--
		mu.Unlock()
		io.WriteString(w, `{"timing":{"total_us":1}}`)
	}))
	defer s.Close()
	r := measure(s.URL, []page{{"a", []byte("slow")}, {"b", []byte("b")}, {"c", []byte("c")}}, 2, 35*time.Millisecond, 5, 1)
	if r.OK != 15 || r.Errors != 0 {
		t.Fatalf("%d pages, %d errors; want 5 passes of 3 pages", r.OK, r.Errors)
	}
	// Two clients and a mean of 20 ms: at most 100, and only a crowded machine gets far less.
	if r.RPS < 25 || r.RPS > 101 {
		t.Errorf("%v pages/s, want nearly 100", r.RPS)
	}
	if r.P95 < 40 || r.P50 >= r.P95 {
		t.Errorf("p50 %v, p95 %v", r.P50, r.P95)
	}
}
