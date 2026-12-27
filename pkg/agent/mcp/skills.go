package mcp

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"strings"

	mcpsdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

const (
	// SkillsExtensionID is the SEP-2640 MCP extension identifier.
	SkillsExtensionID = "io.modelcontextprotocol/skills"
	// SkillsMetaPrefix is the reverse-domain prefix for SEP-2640 resource _meta keys.
	SkillsMetaPrefix = "io.modelcontextprotocol.skills/"

	MethodSkillsList = "skills/list"
	MethodSkillsGet  = "skills/get"

	maxSkillListPages     = 64
	maxSkillResourceBytes = 2 << 20 // 2 MiB cap protects host memory on remote reads
)

// ErrIntegrityMismatch reports that a fetched skill resource did not match the
// byte size or SHA-256 digest declared in the server's skill manifest.
var ErrIntegrityMismatch = errors.New("mcp: skill resource integrity mismatch")

// SkillFrontmatter carries parsed Agent Skills frontmatter metadata advertised
// in SEP-2640 skills/list and skills/get responses.
type SkillFrontmatter struct {
	Name         string   `json:"name,omitempty"`
	Description  string   `json:"description,omitempty"`
	AllowedTools []string `json:"allowed-tools,omitempty"`
	ArgumentHint string   `json:"argument-hint,omitempty"`
}

// SkillResource describes one file belonging to an MCP skill manifest.
type SkillResource struct {
	URI       string         `json:"uri"`
	Digest    string         `json:"digest,omitempty"`
	Size      int64          `json:"size,omitempty"`
	MediaType string         `json:"mimeType,omitempty"`
	Meta      map[string]any `json:"_meta,omitempty"`
}

// Skill is a SEP-2640 skill entry advertised by an MCP server.
type Skill struct {
	URI         string           `json:"uri"`
	Name        string           `json:"name,omitempty"`
	Description string           `json:"description,omitempty"`
	Frontmatter SkillFrontmatter `json:"frontmatter,omitempty"`
	Resources   []SkillResource  `json:"resources,omitempty"`
	Meta        map[string]any   `json:"_meta,omitempty"`
}

// DisplayName returns the canonical skill name from frontmatter or top-level metadata.
func (s Skill) DisplayName() string {
	if name := strings.TrimSpace(s.Frontmatter.Name); name != "" {
		return name
	}
	return strings.TrimSpace(s.Name)
}

// Summary returns the skill description from frontmatter or top-level metadata.
func (s Skill) Summary() string {
	if desc := strings.TrimSpace(s.Frontmatter.Description); desc != "" {
		return desc
	}
	return strings.TrimSpace(s.Description)
}

// PrimaryResource returns the manifest entry matching the skill's primary URI
// (typically SKILL.md). It returns false when the manifest omits an explicit
// resource entry so integrity verification is never bypassed.
func (s Skill) PrimaryResource() (SkillResource, bool) {
	if s.URI != "" {
		for _, r := range s.Resources {
			if r.URI == s.URI {
				return r, true
			}
		}
	}
	for _, r := range s.Resources {
		if strings.HasSuffix(r.URI, "/SKILL.md") || r.URI == "SKILL.md" {
			return r, true
		}
	}
	return SkillResource{}, false
}

type skillsListParams struct {
	mcpsdk.ParamsBase
	Cursor string `json:"cursor,omitempty"`
}

type skillsListResult struct {
	mcpsdk.ResultBase
	Skills     []Skill `json:"skills,omitempty"`
	NextCursor string  `json:"nextCursor,omitempty"`
}

type skillsGetParams struct {
	mcpsdk.ParamsBase
	URI string `json:"uri"`
}

type skillsGetResult struct {
	mcpsdk.ResultBase
	Skill       *Skill           `json:"skill,omitempty"`
	URI         string           `json:"uri,omitempty"`
	Name        string           `json:"name,omitempty"`
	Description string           `json:"description,omitempty"`
	Frontmatter SkillFrontmatter `json:"frontmatter,omitempty"`
	Resources   []SkillResource  `json:"resources,omitempty"`
	Meta        map[string]any   `json:"_meta,omitempty"`
}

func registerSkillMethods(c *mcpsdk.Client) error {
	if err := mcpsdk.AddSendingCustomMethod[*skillsListParams, *skillsListResult](c, MethodSkillsList); err != nil {
		return err
	}
	return mcpsdk.AddSendingCustomMethod[*skillsGetParams, *skillsGetResult](c, MethodSkillsGet)
}

func cloneMeta(m mcpsdk.Meta) map[string]any {
	if len(m) == 0 {
		return nil
	}
	return maps.Clone(map[string]any(m))
}

// ServerExtensions returns a shallow copy of the extension capabilities
// advertised by the server during initialization.
func (c *Client) ServerExtensions() map[string]any {
	if c == nil || c.session == nil {
		return nil
	}
	initRes := c.session.InitializeResult()
	if initRes == nil || initRes.Capabilities == nil || len(initRes.Capabilities.Extensions) == 0 {
		return nil
	}
	return maps.Clone(initRes.Capabilities.Extensions)
}

// SupportsExtension reports whether the server advertised the named MCP
// extension capability (for example, SkillsExtensionID).
func (c *Client) SupportsExtension(id string) bool {
	if id == "" {
		return false
	}
	exts := c.ServerExtensions()
	if exts == nil {
		return false
	}
	_, ok := exts[id]
	return ok
}

// SupportsSkills reports whether the server advertised the SEP-2640 skills extension.
func (c *Client) SupportsSkills() bool {
	return c.SupportsExtension(SkillsExtensionID)
}

// Skills enumerates all skills advertised by a SEP-2640 server.
// Servers that do not advertise io.modelcontextprotocol/skills return (nil, nil).
func (c *Client) Skills(ctx context.Context) ([]Skill, error) {
	if !c.SupportsSkills() {
		return nil, nil
	}
	var (
		out     []Skill
		cursor  string
		visited = make(map[string]bool)
	)
	for range maxSkillListPages {
		res, err := mcpsdk.CallCustomMethod[*skillsListParams, *skillsListResult](
			ctx, c.session, MethodSkillsList, &skillsListParams{Cursor: cursor},
		)
		if err != nil {
			return nil, fmt.Errorf("mcp: listing skills on %s: %w", c.server.describe(), err)
		}
		for _, s := range res.Skills {
			out = append(out, normalizeSkill(s))
		}
		if res.NextCursor == "" {
			cursor = ""
			break
		}
		if visited[res.NextCursor] {
			return nil, fmt.Errorf("mcp: skills/list cursor loop on %s", c.server.describe())
		}
		visited[res.NextCursor] = true
		cursor = res.NextCursor
	}
	if cursor != "" {
		return nil, fmt.Errorf("mcp: skills/list exceeded %d pages on %s", maxSkillListPages, c.server.describe())
	}
	return out, nil
}

// GetSkill fetches a single SEP-2640 skill manifest by URI.
func (c *Client) GetSkill(ctx context.Context, uri string) (*Skill, error) {
	if !c.SupportsSkills() {
		return nil, fmt.Errorf("mcp: server %s does not advertise %s", c.server.describe(), SkillsExtensionID)
	}
	res, err := mcpsdk.CallCustomMethod[*skillsGetParams, *skillsGetResult](
		ctx, c.session, MethodSkillsGet, &skillsGetParams{URI: uri},
	)
	if err != nil {
		return nil, fmt.Errorf("mcp: getting skill %s on %s: %w", uri, c.server.describe(), err)
	}
	var s Skill
	if res.Skill != nil {
		s = *res.Skill
	} else {
		s = Skill{
			URI:         res.URI,
			Name:        res.Name,
			Description: res.Description,
			Frontmatter: res.Frontmatter,
			Resources:   res.Resources,
			Meta:        res.Meta,
		}
	}
	if s.URI == "" {
		s.URI = uri
	}
	norm := normalizeSkill(s)
	return &norm, nil
}

// ReadVerifiedResource fetches a skill resource via resources/read and verifies
// its framing, byte size, and SHA-256 digest against the manifest entry.
func (c *Client) ReadVerifiedResource(ctx context.Context, res SkillResource) (*ResourceContent, error) {
	if strings.TrimSpace(res.URI) == "" {
		return nil, errors.New("mcp: skill resource URI is required")
	}
	items, err := c.ReadResource(ctx, res.URI)
	if err != nil {
		return nil, err
	}
	return validateResourceContent(res, items)
}

func validateResourceContent(res SkillResource, items []ResourceContent) (*ResourceContent, error) {
	if len(items) != 1 {
		return nil, fmt.Errorf("%w: %s returned %d content items, want 1", ErrIntegrityMismatch, res.URI, len(items))
	}
	item := items[0]
	if item.URI != "" && item.URI != res.URI {
		return nil, fmt.Errorf("%w: returned URI %q does not match requested %q", ErrIntegrityMismatch, item.URI, res.URI)
	}
	if item.Text != "" && len(item.Blob) > 0 {
		return nil, fmt.Errorf("%w: %s returned both text and blob content", ErrIntegrityMismatch, res.URI)
	}
	payload := resourcePayload(item)
	if err := verifyResourceIntegrity(res, payload); err != nil {
		return nil, err
	}
	return &item, nil
}

// ReadSkillInstructions fetches and verifies the primary SKILL.md content for s.
func (c *Client) ReadSkillInstructions(ctx context.Context, s Skill) (string, error) {
	primary, ok := s.PrimaryResource()
	if !ok {
		return "", fmt.Errorf("%w: skill %q manifest is missing its primary resource entry", ErrIntegrityMismatch, s.DisplayName())
	}
	item, err := c.ReadVerifiedResource(ctx, primary)
	if err != nil {
		return "", err
	}
	return string(resourcePayload(*item)), nil
}

func resourcePayload(item ResourceContent) []byte {
	if len(item.Blob) > 0 {
		return item.Blob
	}
	return []byte(item.Text)
}

func verifyResourceIntegrity(res SkillResource, payload []byte) error {
	if len(payload) > maxSkillResourceBytes {
		return fmt.Errorf("%w: %s payload %d bytes exceeds limit (%d)", ErrIntegrityMismatch, res.URI, len(payload), maxSkillResourceBytes)
	}
	if res.Size < 0 {
		return fmt.Errorf("%w: %s negative declared size %d", ErrIntegrityMismatch, res.URI, res.Size)
	}
	digest := strings.TrimSpace(res.Digest)
	if strings.EqualFold(digest, "dynamic") {
		return nil
	}
	if digest == "" {
		return fmt.Errorf("%w: %s missing required digest in skill manifest", ErrIntegrityMismatch, res.URI)
	}
	if res.Size > 0 && int64(len(payload)) != res.Size {
		return fmt.Errorf("%w: %s size got %d bytes, want %d", ErrIntegrityMismatch, res.URI, len(payload), res.Size)
	}
	hexWant, ok := strings.CutPrefix(strings.ToLower(digest), "sha256:")
	if !ok || len(hexWant) != sha256.Size*2 {
		return fmt.Errorf("%w: %s unsupported digest %q", ErrIntegrityMismatch, res.URI, digest)
	}
	wantBytes, err := hex.DecodeString(hexWant)
	if err != nil {
		return fmt.Errorf("%w: %s invalid sha256 hex %q", ErrIntegrityMismatch, res.URI, digest)
	}
	sum := sha256.Sum256(payload)
	if subtle.ConstantTimeCompare(sum[:], wantBytes) != 1 {
		return fmt.Errorf("%w: %s sha256 got %x, want %s", ErrIntegrityMismatch, res.URI, sum[:], hexWant)
	}
	return nil
}

func normalizeSkill(s Skill) Skill {
	if s.Name == "" {
		s.Name = strings.TrimSpace(s.Frontmatter.Name)
	}
	if s.Description == "" {
		s.Description = strings.TrimSpace(s.Frontmatter.Description)
	}
	if s.Frontmatter.Name == "" {
		s.Frontmatter.Name = s.Name
	}
	if s.Frontmatter.Description == "" {
		s.Frontmatter.Description = s.Description
	}
	return s
}
