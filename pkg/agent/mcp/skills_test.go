package mcp_test

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/genai-io/sdk-go/pkg/agent/mcp"
	mcpsdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

type testSkillsListParams struct {
	mcpsdk.ParamsBase
	Cursor string `json:"cursor,omitempty"`
}

type testSkillsListResult struct {
	mcpsdk.ResultBase
	Skills     []mcp.Skill `json:"skills,omitempty"`
	NextCursor string      `json:"nextCursor,omitempty"`
}

type testSkillsGetParams struct {
	mcpsdk.ParamsBase
	URI string `json:"uri"`
}

type testSkillsGetResult struct {
	mcpsdk.ResultBase
	Skill *mcp.Skill `json:"skill,omitempty"`
}

func sha256Digest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return fmt.Sprintf("sha256:%x", sum[:])
}

func registerTestSkillsServer(s *mcpsdk.Server) {
	const (
		releaseURI  = "skill://deploy/release/SKILL.md"
		releaseBody = "---\nname: release\ndescription: Run release checklist\n---\nRun release checklist step by step.\n"
		dynURI      = "skill://deploy/release/references/live.md"
		dynBody     = "live checklist"
		tamperedURI = "skill://deploy/tampered/SKILL.md"
		tamperedTxt = "actual tampered content"
		multiURI    = "skill://deploy/multi/SKILL.md"
		privateURI  = "skill://deploy/private/SKILL.md"
	)

	s.AddResource(&mcpsdk.Resource{URI: multiURI, Name: "multi", MIMEType: "text/markdown"},
		func(_ context.Context, req *mcpsdk.ReadResourceRequest) (*mcpsdk.ReadResourceResult, error) {
			return &mcpsdk.ReadResourceResult{
				Contents: []*mcpsdk.ResourceContents{
					{URI: req.Params.URI, Text: "part1"},
					{URI: req.Params.URI, Text: "part2"},
				},
			}, nil
		})

	s.AddResource(&mcpsdk.Resource{URI: releaseURI, Name: "release", MIMEType: "text/markdown"},
		func(_ context.Context, req *mcpsdk.ReadResourceRequest) (*mcpsdk.ReadResourceResult, error) {
			return &mcpsdk.ReadResourceResult{
				Contents: []*mcpsdk.ResourceContents{{
					URI:      req.Params.URI,
					MIMEType: "text/markdown",
					Text:     releaseBody,
					Meta:     mcpsdk.Meta{mcp.SkillsMetaPrefix + "version": "1.0"},
				}},
			}, nil
		})
	s.AddResource(&mcpsdk.Resource{URI: dynURI, Name: "live", MIMEType: "text/markdown"},
		func(_ context.Context, req *mcpsdk.ReadResourceRequest) (*mcpsdk.ReadResourceResult, error) {
			return &mcpsdk.ReadResourceResult{
				Contents: []*mcpsdk.ResourceContents{{URI: req.Params.URI, MIMEType: "text/markdown", Text: dynBody}},
			}, nil
		})
	s.AddResource(&mcpsdk.Resource{URI: tamperedURI, Name: "tampered", MIMEType: "text/markdown"},
		func(_ context.Context, req *mcpsdk.ReadResourceRequest) (*mcpsdk.ReadResourceResult, error) {
			return &mcpsdk.ReadResourceResult{
				Contents: []*mcpsdk.ResourceContents{{URI: req.Params.URI, MIMEType: "text/markdown", Text: tamperedTxt}},
			}, nil
		})

	_ = mcpsdk.AddReceivingCustomMethod(s, mcp.MethodSkillsList,
		func(_ context.Context, _ *mcpsdk.ServerSession, params *testSkillsListParams) (*testSkillsListResult, error) {
			if params.Cursor == "" {
				return &testSkillsListResult{
					Skills: []mcp.Skill{{
						URI: releaseURI,
						Frontmatter: mcp.SkillFrontmatter{
							Name:        "release",
							Description: "Run release checklist",
						},
						Resources: []mcp.SkillResource{
							{URI: releaseURI, Digest: sha256Digest(releaseBody), Size: int64(len(releaseBody)), MediaType: "text/markdown"},
							{URI: dynURI, Digest: "dynamic", MediaType: "text/markdown"},
						},
					}},
					NextCursor: "page-2",
				}, nil
			}
			return &testSkillsListResult{
				Skills: []mcp.Skill{{
					URI: tamperedURI,
					Frontmatter: mcp.SkillFrontmatter{
						Name:        "tampered",
						Description: "Digest mismatch test",
					},
					Resources: []mcp.SkillResource{
						{URI: tamperedURI, Digest: sha256Digest("expected original content"), Size: int64(len(tamperedTxt))},
					},
				}},
			}, nil
		})

	_ = mcpsdk.AddReceivingCustomMethod(s, mcp.MethodSkillsGet,
		func(_ context.Context, _ *mcpsdk.ServerSession, params *testSkillsGetParams) (*testSkillsGetResult, error) {
			if params.URI != privateURI {
				return nil, fmt.Errorf("skill not found: %s", params.URI)
			}
			return &testSkillsGetResult{
				Skill: &mcp.Skill{
					URI: privateURI,
					Frontmatter: mcp.SkillFrontmatter{
						Name:        "private",
						Description: "Unlisted private skill",
					},
				},
			}, nil
		})
}

func TestSkillsExtensionUnsupportedServerReturnsNil(t *testing.T) {
	c := connect(t, "plain")
	if c.SupportsSkills() {
		t.Fatal("plain server unexpectedly advertises skills extension")
	}
	skills, err := c.Skills(t.Context())
	if err != nil {
		t.Fatalf("Skills on plain server: %v", err)
	}
	if len(skills) != 0 {
		t.Fatalf("Skills = %+v, want empty", skills)
	}
	if _, err := c.GetSkill(t.Context(), "skill://x/SKILL.md"); err == nil {
		t.Fatal("GetSkill should fail when server does not advertise skills extension")
	}
}

func TestSkillsExtensionDiscoveryVerificationAndMeta(t *testing.T) {
	// Spin up a real SEP-2640 server via the test binary subprocess with skillsEnv.
	c, err := mcp.Connect(t.Context(), mcp.Server{
		Name:    "deploy",
		Command: testBinaryPath(t),
		Env:     map[string]string{serverEnv: "1", skillsEnv: "1"},
	})
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	t.Cleanup(func() { _ = c.Close() })

	if !c.SupportsSkills() {
		t.Fatal("expected server to advertise io.modelcontextprotocol/skills")
	}
	exts := c.ServerExtensions()
	if _, ok := exts[mcp.SkillsExtensionID]; !ok {
		t.Fatalf("ServerExtensions = %#v, missing %s", exts, mcp.SkillsExtensionID)
	}

	skills, err := c.Skills(t.Context())
	if err != nil {
		t.Fatalf("Skills: %v", err)
	}
	if len(skills) != 2 {
		t.Fatalf("len(skills) = %d, want 2 (paginated): %+v", len(skills), skills)
	}
	if skills[0].DisplayName() != "release" || skills[1].DisplayName() != "tampered" {
		t.Fatalf("unexpected skills: %+v", skills)
	}

	// Valid skill passes SHA-256 & byte-size check and preserves _meta.
	primary, ok := skills[0].PrimaryResource()
	if !ok {
		t.Fatal("missing primary resource")
	}
	item, err := c.ReadVerifiedResource(t.Context(), primary)
	if err != nil {
		t.Fatalf("ReadVerifiedResource valid skill: %v", err)
	}
	if !strings.Contains(item.Text, "Run release checklist") {
		t.Fatalf("unexpected content: %q", item.Text)
	}
	if item.Meta[mcp.SkillsMetaPrefix+"version"] != "1.0" {
		t.Fatalf("resource _meta = %#v, want version=1.0", item.Meta)
	}

	text, err := c.ReadSkillInstructions(t.Context(), skills[0])
	if err != nil || !strings.Contains(text, "Run release checklist") {
		t.Fatalf("ReadSkillInstructions = (%q, %v)", text, err)
	}

	// Dynamic digest skips hash check.
	dynRes := skills[0].Resources[1]
	dynItem, err := c.ReadVerifiedResource(t.Context(), dynRes)
	if err != nil || !strings.Contains(dynItem.Text, "live checklist") {
		t.Fatalf("dynamic resource = (%+v, %v)", dynItem, err)
	}

	// Tampered skill MUST fail with ErrIntegrityMismatch.
	if _, err := c.ReadSkillInstructions(t.Context(), skills[1]); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("tampered skill err = %v, want ErrIntegrityMismatch", err)
	}
	// Wrong byte size, negative size, missing digest, unsupported digest, Blob+Text smuggling,
	// multiple items, and missing manifest entry must all fail closed with ErrIntegrityMismatch.
	wrongSize := primary
	wrongSize.Size = primary.Size + 10
	if _, err := c.ReadVerifiedResource(t.Context(), wrongSize); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("wrong size err = %v, want ErrIntegrityMismatch", err)
	}
	negSize := primary
	negSize.Size = -1
	if _, err := c.ReadVerifiedResource(t.Context(), negSize); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("negative size err = %v, want ErrIntegrityMismatch", err)
	}
	noDigest := primary
	noDigest.Digest = ""
	if _, err := c.ReadVerifiedResource(t.Context(), noDigest); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("empty digest err = %v, want ErrIntegrityMismatch", err)
	}
	badAlg := primary
	badAlg.Digest = "md5:deadbeef"
	if _, err := c.ReadVerifiedResource(t.Context(), badAlg); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("bad digest alg err = %v, want ErrIntegrityMismatch", err)
	}
	multiRes := mcp.SkillResource{URI: "skill://deploy/multi/SKILL.md", Digest: "dynamic"}
	if _, err := c.ReadVerifiedResource(t.Context(), multiRes); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("multi-item resource err = %v, want ErrIntegrityMismatch", err)
	}
	noManifestSkill := mcp.Skill{URI: primary.URI, Name: "nomani"}
	if _, err := c.ReadSkillInstructions(t.Context(), noManifestSkill); !errors.Is(err, mcp.ErrIntegrityMismatch) {
		t.Fatalf("missing manifest entry err = %v, want ErrIntegrityMismatch", err)
	}

	// skills/get fetches a single unlisted skill by URI.
	got, err := c.GetSkill(t.Context(), "skill://deploy/private/SKILL.md")
	if err != nil {
		t.Fatalf("GetSkill: %v", err)
	}
	if got.DisplayName() != "private" {
		t.Fatalf("GetSkill name = %q, want private", got.DisplayName())
	}
}
