//go:build profiling

package main

import (
	"log"
	"os"
	"runtime/pprof"
	"time"
)

// Only in the image tools/pgo.sh collects the profile with: records the first PROFILE_SECONDS, then exits.
func init() {
	f, err := os.Create("/out/go.pgo")
	if err != nil {
		log.Fatal(err)
	}
	if err := pprof.StartCPUProfile(f); err != nil {
		log.Fatal(err)
	}
	time.AfterFunc(time.Duration(env("PROFILE_SECONDS", 60))*time.Second, func() {
		pprof.StopCPUProfile()
		if err := f.Close(); err != nil {
			log.Fatal(err)
		}
		os.Exit(0)
	})
}
