package mcp

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"testing"
)

func TestValidateResourceContentSecurityChecks(t *testing.T) {
	benign := []byte("benign content")
	sum := sha256.Sum256(benign)
	validRes := SkillResource{
		URI:    "skill://srv/s/SKILL.md",
		Digest: fmt.Sprintf("sha256:%x", sum[:]),
		Size:   int64(len(benign)),
	}

	// Both Text and Blob set simultaneously must be rejected (differential smuggling).
	if _, err := validateResourceContent(validRes, []ResourceContent{{
		URI:  validRes.URI,
		Blob: benign,
		Text: "malicious smuggled text",
	}}); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("Blob+Text err = %v, want ErrIntegrityMismatch", err)
	}

	// Mismatched URI must be rejected.
	if _, err := validateResourceContent(validRes, []ResourceContent{{
		URI:  "skill://srv/other/SKILL.md",
		Text: string(benign),
	}}); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("mismatched URI err = %v, want ErrIntegrityMismatch", err)
	}

	// Oversized payload (> 2 MiB) must be rejected even for dynamic resources.
	oversized := make([]byte, maxSkillResourceBytes+1)
	if _, err := validateResourceContent(SkillResource{
		URI:    validRes.URI,
		Digest: "dynamic",
	}, []ResourceContent{{
		URI:  validRes.URI,
		Blob: oversized,
	}}); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("oversized err = %v, want ErrIntegrityMismatch", err)
	}
}
