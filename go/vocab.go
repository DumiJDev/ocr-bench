package main

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"
)

type token struct {
	json []byte
	// command is a LaTeX command such as \alpha: a letter right after it needs a space between.
	command, letter bool
}

// vocab is the recognizer's tokens, ready to write into JSON. Token id 0 is the CTC blank.
type vocab struct {
	longSide int
	tokens   []token
}

func loadVocab(meta string) (*vocab, error) {
	raw, err := os.ReadFile(meta)
	if err != nil {
		return nil, err
	}
	var m struct {
		LongSide int    `json:"det_long_side"`
		Vocab    string `json:"vocab"`
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	var v struct {
		Chars []string `json:"chars"`
	}
	if err := json.Unmarshal([]byte(m.Vocab), &v); err != nil {
		return nil, err
	}
	r := &vocab{longSide: m.LongSide, tokens: make([]token, len(v.Chars))}
	for i, c := range v.Chars {
		var b bytes.Buffer
		e := json.NewEncoder(&b)
		e.SetEscapeHTML(false)
		if err := e.Encode(c); err != nil {
			return nil, err
		}
		quoted := bytes.TrimSpace(b.Bytes())
		first, _ := utf8.DecodeRuneInString(c)
		notLetter := func(r rune) bool { return !unicode.IsLetter(r) }
		r.tokens[i] = token{
			json:    bytes.Clone(quoted[1 : len(quoted)-1]),
			command: utf8.RuneCountInString(c) > 2 && c[0] == '\\' && !strings.ContainsFunc(c[1:], notLetter),
			letter:  unicode.IsLetter(first),
		}
	}
	return r, nil
}

func (v *vocab) write(out []byte, ids []int32) []byte {
	for i, id := range ids {
		t := &v.tokens[id-1]
		out = append(out, t.json...)
		if t.command && i+1 < len(ids) && v.tokens[ids[i+1]-1].letter {
			out = append(out, ' ')
		}
	}
	return out
}
