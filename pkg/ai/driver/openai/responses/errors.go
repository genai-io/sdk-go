package responses

import (
	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/internal/errs"
	"github.com/genai-io/sdk-go/pkg/ai/driver/openai/internal/oai"
)

var fail = errs.For(name, oai.Details)

func (d *driver) responseError(code, message string) error {
	if message == "" {
		message = "responses API failed"
	}
	err := &ai.Error{Driver: name, Code: code, Message: message}
	if errs.IsContextExceededMessage(message) {
		err.Kind = ai.KindContextExceeded
		return err
	}
	switch code {
	case "server_error", "rate_limit_exceeded", "vector_store_timeout":
		err.Kind = ai.KindOverloaded
	default:
		err.Kind = ai.KindInvalidRequest
	}
	return err
}
