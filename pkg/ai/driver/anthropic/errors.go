package anthropic

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai/driver/internal/errs"
)

type errorEnvelope struct {
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

type statusError struct{ errs.Details }

func (e *statusError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("%s: %s", e.Code, e.Message)
	}
	return e.Message
}

func readAPIError(res *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	var envelope errorEnvelope
	_ = json.Unmarshal(raw, &envelope)

	message := strings.TrimSpace(envelope.Error.Message)
	if message == "" {
		message = strings.TrimSpace(string(raw))
	}
	return &statusError{errs.Details{
		Status:   res.StatusCode,
		Code:     envelope.Error.Type,
		Message:  message,
		Response: res,
	}}
}

func details(err error) errs.Details {
	var se *statusError
	if errors.As(err, &se) {
		return se.Details
	}
	return errs.Details{}
}
