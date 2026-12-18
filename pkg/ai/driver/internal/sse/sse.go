package sse

import (
	"bufio"
	"bytes"
	"io"
	"iter"
)

type Event struct {
	Type string
	Data []byte
}

func Events(r io.Reader) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		br := bufio.NewReaderSize(r, 64*1024)
		var eventType string
		var data bytes.Buffer
		hasData := false

		flush := func() bool {
			if !hasData {
				eventType = ""
				return true
			}
			ev := Event{
				Type: eventType,
				Data: bytes.Clone(data.Bytes()),
			}
			eventType = ""
			data.Reset()
			hasData = false
			return yield(ev, nil)
		}

		for {
			line, err := br.ReadBytes('\n')
			if len(line) > 0 {
				line = bytes.TrimRight(line, "\r\n")
				if len(line) == 0 {
					if !flush() {
						return
					}
				} else if line[0] != ':' {
					field, value, hasColon := bytes.Cut(line, []byte(":"))
					if !hasColon {
						value = nil
					} else if len(value) > 0 && value[0] == ' ' {
						value = value[1:]
					}
					switch string(field) {
					case "event":
						eventType = string(value)
					case "data":
						if hasData {
							data.WriteByte('\n')
						}
						data.Write(value)
						hasData = true
					}
				}
			}
			if err != nil {
				if err == io.EOF {
					flush()
					return
				}
				yield(Event{}, err)
				return
			}
		}
	}
}
