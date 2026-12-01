//! Skills served over MCP (`io.modelcontextprotocol/skills`).
//!
//! A skill is a `SKILL.md` with YAML frontmatter carrying at least `name` and
//! `description`. Serving it from the server, rather than copying it into each
//! agent's skills directory, means any host that speaks the extension gets it
//! with no install step, and gets the new version when the host app updates.
//!
//! Each skill here is a single file. The extension allows more (references,
//! scripts), but every extra file is another entry the user re-approves when
//! it changes, so a skill that fits in one file should stay in one file.
//!
//! The manifest a host checks against (URI, `sha256:` digest and byte size of
//! every file) is computed once, when the skill is added, from the exact bytes
//! that `resources/read` will later return. Computing it anywhere else would
//! let the advertised digest and the served bytes disagree, which a host is
//! required to treat as a failed verification.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// The extension's identifier, used as the key under `capabilities.extensions`.
pub const SKILLS_EXTENSION: &str = "io.modelcontextprotocol/skills";

/// MIME type for a `SKILL.md`, as the extension recommends.
pub const SKILL_MIME: &str = "text/markdown";

/// One served skill: its manifest entry plus the text behind it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillDoc {
    /// `skill://<name>/SKILL.md`. The final path segment before the file must
    /// equal the frontmatter `name`, which is why it is derived, not given.
    pub uri: String,
    /// Every frontmatter field, verbatim. The extension requires the listed
    /// frontmatter to match the file's own, field for field.
    pub frontmatter: Map<String, Value>,
    /// `sha256:` followed by 64 lowercase hex characters, over `text`'s bytes.
    pub digest: String,
    /// Byte length of `text`, the same bytes the digest covers.
    pub size: u64,
    pub text: String,
}

impl SkillDoc {
    /// Parse a `SKILL.md`. Fails with a sentence when the file has no
    /// frontmatter, or the frontmatter has no `name` or `description`, because
    /// a host would reject such a skill anyway and it is better found at
    /// startup than reported by a client nobody is watching.
    pub fn parse(text: impl Into<String>) -> Result<Self, String> {
        let text = text.into();
        let frontmatter = parse_frontmatter(&text)?;
        let name = frontmatter
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
            .ok_or("SKILL.md frontmatter has no `name`")?
            .to_string();
        if frontmatter
            .get("description")
            .and_then(Value::as_str)
            .filter(|d| !d.trim().is_empty())
            .is_none()
        {
            return Err(format!("skill `{name}` has no `description`"));
        }
        if !is_valid_name(&name) {
            return Err(format!(
                "skill name `{name}` must be lowercase letters, digits and hyphens"
            ));
        }
        let digest = format!("sha256:{:x}", Sha256::digest(text.as_bytes()));
        Ok(Self {
            uri: format!("skill://{name}/SKILL.md"),
            frontmatter,
            digest,
            size: text.len() as u64,
            text,
        })
    }

    pub fn name(&self) -> &str {
        self.frontmatter
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    pub fn description(&self) -> &str {
        self.frontmatter
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    /// The `Skill` object for `skills/list` and `skills/get`.
    pub fn manifest(&self) -> Value {
        serde_json::json!({
            "uri": self.uri,
            "frontmatter": self.frontmatter,
            "resources": [{
                "uri": self.uri,
                "digest": self.digest,
                "size": self.size,
            }],
        })
    }

    /// The `Resource` object for `resources/list`.
    pub fn resource(&self) -> Value {
        serde_json::json!({
            "uri": self.uri,
            "name": self.name(),
            "description": self.description(),
            "mimeType": SKILL_MIME,
            "size": self.size,
        })
    }
}

/// Agent Skills names: lowercase alphanumerics and single hyphens, which is
/// also what keeps the name safe to use as a URI segment.
fn is_valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('-')
        && !name.ends_with('-')
        && !name.contains("--")
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Read the `---` delimited block at the top of the file.
///
/// Deliberately a small subset of YAML (one `key: value` per line, values
/// optionally quoted) rather than a YAML dependency. That is the whole of
/// what skill frontmatter uses in practice, and a value this parser cannot
/// read is rejected loudly rather than guessed at.
fn parse_frontmatter(text: &str) -> Result<Map<String, Value>, String> {
    let mut lines = text.lines();
    if lines.next().map(str::trim_end) != Some("---") {
        return Err("SKILL.md does not start with `---` frontmatter".into());
    }
    let mut map = Map::new();
    for line in lines {
        let line = line.trim_end();
        if line == "---" {
            return Ok(map);
        }
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| format!("cannot read frontmatter line `{line}`"))?;
        if key.starts_with(char::is_whitespace) {
            return Err(format!(
                "nested frontmatter is not supported (line `{line}`)"
            ));
        }
        map.insert(key.trim().to_string(), Value::String(unquote(value.trim())));
    }
    Err("SKILL.md frontmatter is not closed with `---`".into())
}

fn unquote(value: &str) -> String {
    for quote in ['"', '\''] {
        if value.len() >= 2 && value.starts_with(quote) && value.ends_with(quote) {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = "---\nname: gnomon\ndescription: \"Draw: diagrams\"\n---\n\n# Body\n";

    #[test]
    fn frontmatter_is_read_and_unquoted() {
        let doc = SkillDoc::parse(DOC).unwrap();
        assert_eq!(doc.name(), "gnomon");
        assert_eq!(doc.description(), "Draw: diagrams");
        assert_eq!(doc.uri, "skill://gnomon/SKILL.md");
    }

    /// The digest is what a host verifies the read against, so it has to be
    /// over exactly the served bytes, in exactly the spec's spelling.
    #[test]
    fn digest_and_size_cover_the_served_bytes() {
        let doc = SkillDoc::parse(DOC).unwrap();
        assert_eq!(doc.size, DOC.len() as u64);
        let hex = doc.digest.strip_prefix("sha256:").unwrap();
        assert_eq!(hex.len(), 64);
        assert!(hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_eq!(hex, format!("{:x}", Sha256::digest(DOC.as_bytes())));
    }

    #[test]
    fn the_manifest_lists_the_skill_file_itself() {
        let m = SkillDoc::parse(DOC).unwrap().manifest();
        assert_eq!(m["resources"][0]["uri"], m["uri"]);
        assert_eq!(m["frontmatter"]["name"], "gnomon");
    }

    #[test]
    fn malformed_skills_are_refused_with_a_reason() {
        assert!(SkillDoc::parse("# no frontmatter").unwrap_err().contains("---"));
        assert!(SkillDoc::parse("---\ndescription: x\n---\n").unwrap_err().contains("name"));
        assert!(SkillDoc::parse("---\nname: x\n---\n").unwrap_err().contains("description"));
        assert!(SkillDoc::parse("---\nname: Bad Name\ndescription: x\n---\n").is_err());
        assert!(SkillDoc::parse("---\nname: x\ndescription: y\n").unwrap_err().contains("closed"));
    }
}
