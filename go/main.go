// OCR service: PNG page in, text lines out.
package main

import (
	"cmp"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
)

func env(name string, otherwise int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil {
		return v
	}
	return otherwise
}

func main() {
	models := os.Getenv("MODEL_DIR")
	if models == "" {
		models = "/models"
	}
	v, err := loadVocab(filepath.Join(models, "meta.json"))
	if err != nil {
		log.Fatal(err)
	}
	ort, err := openRuntime(models, env("INTRA_THREADS", 1))
	if err != nil {
		log.Fatal(err)
	}
	p := &pipeline{vocab: v, ort: ort}
	log.Fatal(http.ListenAndServe(cmp.Or(os.Getenv("HOST"), "0.0.0.0")+":"+strconv.Itoa(env("PORT", 8080)), newServer(p, env("WORKERS", 4), env("QUEUE", 64))))
}
