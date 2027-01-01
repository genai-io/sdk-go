package google

import (
	"strings"
	"time"
)

// Wire types for Google Gemini Live (BidiGenerateContent) over WebSocket.

type clientMessage struct {
	Setup         *bidiSetup         `json:"setup,omitempty"`
	ClientContent *bidiClientContent `json:"clientContent,omitempty"`
	RealtimeInput *bidiRealtimeInput `json:"realtimeInput,omitempty"`
	ToolResponse  *bidiToolResponse  `json:"toolResponse,omitempty"`
}

type bidiSetup struct {
	Model                    string                 `json:"model"`
	GenerationConfig         *bidiGenerationConfig  `json:"generationConfig,omitempty"`
	SystemInstruction        *bidiContent           `json:"systemInstruction,omitempty"`
	Tools                    []*bidiTool            `json:"tools,omitempty"`
	RealtimeInputConfig      *realtimeInputConfig   `json:"realtimeInputConfig,omitempty"`
	SessionResumption        *sessionResumptionCfg  `json:"sessionResumption,omitempty"`
	InputAudioTranscription  *audioTranscriptionCfg `json:"inputAudioTranscription,omitempty"`
	OutputAudioTranscription *audioTranscriptionCfg `json:"outputAudioTranscription,omitempty"`
}

type bidiGenerationConfig struct {
	ResponseModalities []string      `json:"responseModalities,omitempty"`
	SpeechConfig       *speechConfig `json:"speechConfig,omitempty"`
}

type speechConfig struct {
	VoiceConfig *voiceConfig `json:"voiceConfig,omitempty"`
}

type voiceConfig struct {
	PrebuiltVoiceConfig *prebuiltVoiceConfig `json:"prebuiltVoiceConfig,omitempty"`
}

type prebuiltVoiceConfig struct {
	VoiceName string `json:"voiceName,omitempty"`
}

type realtimeInputConfig struct {
	AutomaticActivityDetection *automaticActivityDetection `json:"automaticActivityDetection,omitempty"`
}

type automaticActivityDetection struct {
	Disabled bool `json:"disabled,omitempty"`
}

type sessionResumptionCfg struct {
	Handle string `json:"handle,omitempty"`
}

type audioTranscriptionCfg struct{}

type bidiTool struct {
	FunctionDeclarations []*bidiFunctionDeclaration `json:"functionDeclarations,omitempty"`
}

type bidiFunctionDeclaration struct {
	Name                 string `json:"name"`
	Description          string `json:"description,omitempty"`
	ParametersJSONSchema any    `json:"parametersJsonSchema,omitempty"`
}

type bidiContent struct {
	Role  string      `json:"role,omitempty"`
	Parts []*bidiPart `json:"parts,omitempty"`
}

type bidiPart struct {
	Text       string    `json:"text,omitempty"`
	Thought    bool      `json:"thought,omitempty"`
	InlineData *bidiBlob `json:"inlineData,omitempty"`
}

type bidiBlob struct {
	MIMEType string `json:"mimeType,omitempty"`
	Data     []byte `json:"data,omitempty"`
}

type bidiClientContent struct {
	Turns        []*bidiContent `json:"turns,omitempty"`
	TurnComplete bool           `json:"turnComplete"`
}

type bidiRealtimeInput struct {
	Audio         *bidiBlob     `json:"audio,omitempty"`
	ActivityStart *emptyMessage `json:"activityStart,omitempty"`
	ActivityEnd   *emptyMessage `json:"activityEnd,omitempty"`
}

type emptyMessage struct{}

type bidiToolResponse struct {
	FunctionResponses []*bidiFunctionResponse `json:"functionResponses,omitempty"`
}

type bidiFunctionResponse struct {
	ID       string         `json:"id,omitempty"`
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

// Server-to-client messages.

type serverMessage struct {
	SetupComplete           *emptyMessage            `json:"setupComplete,omitempty"`
	ServerContent           *bidiServerContent       `json:"serverContent,omitempty"`
	ToolCall                *bidiToolCall            `json:"toolCall,omitempty"`
	ToolCallCancellation    *bidiToolCallCancel      `json:"toolCallCancellation,omitempty"`
	GoAway                  *bidiGoAway              `json:"goAway,omitempty"`
	SessionResumptionUpdate *sessionResumptionUpdate `json:"sessionResumptionUpdate,omitempty"`
	Error                   *bidiError               `json:"error,omitempty"`
}

type bidiServerContent struct {
	ModelTurn           *bidiContent   `json:"modelTurn,omitempty"`
	TurnComplete        bool           `json:"turnComplete,omitempty"`
	Interrupted         bool           `json:"interrupted,omitempty"`
	InputTranscription  *transcription `json:"inputTranscription,omitempty"`
	OutputTranscription *transcription `json:"outputTranscription,omitempty"`
}

type transcription struct {
	Text     string `json:"text,omitempty"`
	Finished bool   `json:"finished,omitempty"`
}

type bidiToolCall struct {
	FunctionCalls []*bidiFunctionCall `json:"functionCalls,omitempty"`
}

type bidiFunctionCall struct {
	ID   string         `json:"id,omitempty"`
	Name string         `json:"name,omitempty"`
	Args map[string]any `json:"args,omitempty"`
}

type bidiToolCallCancel struct {
	IDs []string `json:"ids,omitempty"`
}

type bidiGoAway struct {
	TimeLeft string `json:"timeLeft,omitempty"`
}

type sessionResumptionUpdate struct {
	NewHandle string `json:"newHandle,omitempty"`
	Resumable bool   `json:"resumable,omitempty"`
}

type bidiError struct {
	Code    int    `json:"code,omitempty"`
	Status  string `json:"status,omitempty"`
	Message string `json:"message,omitempty"`
}

func parseProtoDuration(s string) time.Duration {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0
	}
	return d
}
