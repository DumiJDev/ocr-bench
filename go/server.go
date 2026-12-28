package main

import (
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
)

const maxBody = 64 << 20

type job struct {
	body  []byte
	reply []byte
	err   error
	done  chan struct{}
}

// server answers POST /ocr and GET /health. A fixed set of workers reads the pages.
type server struct {
	jobs chan *job
	// places holds one entry per page in the service, running or waiting.
	places chan struct{}
}

func newServer(p *pipeline, workers, queue int) http.Handler {
	s := &server{jobs: make(chan *job, workers+queue), places: make(chan struct{}, workers+queue)}
	for range workers {
		go func() {
			k := newWorker()
			for j := range s.jobs {
				s.work(p, k, j)
			}
		}()
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /ocr", s.ocr)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { reply(w, 200, []byte("ok")) })
	return mux
}

func (s *server) work(p *pipeline, k *worker, j *job) {
	defer close(j.done)
	defer func() {
		if r := recover(); r != nil {
			j.err = fmt.Errorf("panic: %v", r)
		}
	}()
	j.reply, j.err = p.run(k, j.body)
}

func reply(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	w.Write(body)
}

func fail(w http.ResponseWriter, status int, m string) {
	reply(w, status, []byte(`{"error":"`+m+`"}`))
}

func (s *server) ocr(w http.ResponseWriter, r *http.Request) {
	select {
	case s.places <- struct{}{}:
		defer func() { <-s.places }()
	default:
		io.Copy(io.Discard, r.Body)
		fail(w, http.StatusServiceUnavailable, "queue full")
		return
	}
	var body cbuf
	defer body.free()
	n, err := read(r, &body)
	if err != nil {
		fail(w, http.StatusBadRequest, "body too large or incomplete")
		return
	}
	j := &job{body: body.bytes(n), done: make(chan struct{})}
	s.jobs <- j
	<-j.done
	var bad badImage
	switch {
	case j.err == nil:
		reply(w, http.StatusOK, j.reply)
	case errors.As(j.err, &bad):
		fail(w, http.StatusBadRequest, string(bad))
	default:
		log.Print(j.err)
		fail(w, http.StatusInternalServerError, "internal error")
	}
}

// read puts the whole request body in b and returns its length.
func read(r *http.Request, b *cbuf) (int, error) {
	if r.ContentLength > maxBody {
		return 0, errors.New("too large")
	}
	b.bytes(int(max(r.ContentLength, 64)))
	for n := 0; ; {
		if n == b.n {
			if n >= maxBody {
				return 0, errors.New("too large")
			}
			b.grow(n)
		}
		m, err := r.Body.Read(b.bytes(b.n)[n:])
		n += m
		if err == io.EOF {
			return n, nil
		}
		if err != nil {
			return 0, err
		}
	}
}
