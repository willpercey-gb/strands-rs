//! Both protocol eras, and skills over MCP, end to end through the real shim.
//!
//! Each test spawns a bridge and runs the shim binary as an agent CLI would.
//! The unit tests prove the pieces; these prove what a client actually sees,
//! which is where a field in the wrong place fails silently.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use strands_claude_mcp::{Bridge, BridgeClient, BridgeRequest, SkillDoc};

const SKILL: &str = "---\nname: diagrams\ndescription: Draw diagrams with the bundled engine.\n---\n\n# Diagrams\n\nValidate, then render.\n";

struct Shim {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Shim {
    /// `name` doubles as the port seed, so each test needs its own.
    fn start(name: &str) -> Self {
        let bridge = Bridge::builder(name)
            .instructions("Use these for diagrams.")
            .skill(SkillDoc::parse(SKILL).expect("valid skill"))
            .build();
        let port = bridge.port();
        bridge.spawn();
        let client = BridgeClient::new(port);
        for _ in 0..50 {
            if client.call(&BridgeRequest::Ping).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        let mut child = Command::new(env!("CARGO_BIN_EXE_strands-claude-mcp-shim"))
            .args(["--name", name, "--port", &port.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("shim binary should run");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout, next_id: 1 }
    }

    fn send(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).expect("shim should answer");
        let response: Value = serde_json::from_str(&line).expect("valid JSON-RPC");
        assert_eq!(response["id"], id, "response to the wrong request: {line}");
        response
    }

    /// A stateless-revision request: version and capabilities in `_meta`.
    fn modern(&mut self, method: &str, mut params: Value) -> Value {
        params["_meta"] = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": { "name": "test", "version": "0" },
        });
        self.send(method, params)
    }
}

impl Drop for Shim {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

#[test]
fn discover_describes_the_server_without_a_handshake() {
    let mut shim = Shim::start("test_proto_discover");
    let r = shim.modern("server/discover", json!({}));
    let result = &r["result"];
    assert_eq!(result["resultType"], "complete", "{r}");
    assert_eq!(result["supportedVersions"][0], "2026-07-28");
    assert!(result["supportedVersions"]
        .as_array()
        .unwrap()
        .contains(&json!("2024-11-05")));
    assert_eq!(result["instructions"], "Use these for diagrams.");
    assert!(result["capabilities"]["extensions"]["io.modelcontextprotocol/skills"].is_object());
    assert!(result["capabilities"]["resources"].is_object());
    assert_eq!(result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "test_proto_discover");
    assert!(result["ttlMs"].is_u64());
    assert_eq!(result["cacheScope"], "public");
}

/// The version the client must retry with travels in the error, so a client
/// on a revision we do not speak can recover rather than give up.
#[test]
fn an_unknown_version_names_the_ones_we_speak() {
    let mut shim = Shim::start("test_proto_badversion");
    let r = shim.send(
        "tools/list",
        json!({ "_meta": {
            "io.modelcontextprotocol/protocolVersion": "1900-01-01",
            "io.modelcontextprotocol/clientCapabilities": {},
        }}),
    );
    assert_eq!(r["error"]["code"], -32022, "{r}");
    assert_eq!(r["error"]["data"]["requested"], "1900-01-01");
    assert_eq!(r["error"]["data"]["supported"][0], "2026-07-28");
}

#[test]
fn a_stateless_request_without_a_version_is_refused() {
    let mut shim = Shim::start("test_proto_noversion");
    let r = shim.send("tools/list", json!({}));
    assert_eq!(r["error"]["code"], -32602, "{r}");
}

/// Most agent CLIs still open with `initialize`. Losing them to support the
/// new revision would remove the server from exactly the sessions it serves.
#[test]
fn handshake_clients_still_work() {
    let mut shim = Shim::start("test_proto_legacy");
    let r = shim.send(
        "initialize",
        json!({ "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "old", "version": "0" } }),
    );
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18", "{r}");
    assert_eq!(r["result"]["serverInfo"]["name"], "test_proto_legacy");
    assert_eq!(r["result"]["instructions"], "Use these for diagrams.");

    // After the handshake, requests carry no `_meta` and are still served.
    let r = shim.send("tools/list", json!({}));
    assert!(r["result"]["tools"].is_array(), "{r}");
}

#[test]
fn an_unknown_handshake_version_is_offered_our_newest() {
    let mut shim = Shim::start("test_proto_legacy_unknown");
    let r = shim.send("initialize", json!({ "protocolVersion": "2023-01-01" }));
    assert_eq!(r["result"]["protocolVersion"], "2025-11-25", "{r}");
}

#[test]
fn skills_list_carries_a_verifiable_manifest() {
    let mut shim = Shim::start("test_proto_skills_list");
    let r = shim.modern("skills/list", json!({}));
    let skills = r["result"]["skills"].as_array().expect("skills array");
    assert_eq!(skills.len(), 1, "{r}");
    let skill = &skills[0];
    assert_eq!(skill["uri"], "skill://diagrams/SKILL.md");
    assert_eq!(skill["frontmatter"]["name"], "diagrams");
    assert_eq!(
        skill["frontmatter"]["description"],
        "Draw diagrams with the bundled engine."
    );
    let file = &skill["resources"][0];
    assert_eq!(file["uri"], skill["uri"]);
    assert_eq!(file["size"], SKILL.len() as u64);
    assert_eq!(
        file["digest"],
        format!("sha256:{:x}", Sha256::digest(SKILL.as_bytes()))
    );
    assert!(r["result"]["ttlMs"].is_u64());
}

/// A host checks the bytes it reads against the digest it was listed, and
/// discards the skill on a mismatch. This is that check.
#[test]
fn the_read_matches_the_advertised_digest() {
    let mut shim = Shim::start("test_proto_skills_read");
    let listed = shim.modern("skills/list", json!({}));
    let entry = &listed["result"]["skills"][0]["resources"][0];

    let r = shim.modern("resources/read", json!({ "uri": "skill://diagrams/SKILL.md" }));
    let content = &r["result"]["contents"][0];
    assert_eq!(content["mimeType"], "text/markdown", "{r}");
    let text = content["text"].as_str().unwrap();
    assert_eq!(text.len() as u64, entry["size"].as_u64().unwrap());
    assert_eq!(
        format!("sha256:{:x}", Sha256::digest(text.as_bytes())),
        entry["digest"].as_str().unwrap()
    );
}

#[test]
fn skills_get_answers_served_uris_and_refuses_others() {
    let mut shim = Shim::start("test_proto_skills_get");
    let r = shim.modern("skills/get", json!({ "uri": "skill://diagrams/SKILL.md" }));
    assert_eq!(r["result"]["skill"]["frontmatter"]["name"], "diagrams", "{r}");

    let r = shim.modern("skills/get", json!({ "uri": "skill://nope/SKILL.md" }));
    assert_eq!(r["error"]["code"], -32602, "{r}");
    let r = shim.modern("resources/read", json!({ "uri": "skill://nope/SKILL.md" }));
    assert_eq!(r["error"]["code"], -32602, "{r}");
}

/// Clients without the extension still find the guidance as a resource.
#[test]
fn skill_files_are_listed_as_resources() {
    let mut shim = Shim::start("test_proto_resources");
    let r = shim.modern("resources/list", json!({}));
    let res = &r["result"]["resources"][0];
    assert_eq!(res["uri"], "skill://diagrams/SKILL.md", "{r}");
    assert_eq!(res["name"], "diagrams");
    assert_eq!(res["mimeType"], "text/markdown");
}

#[test]
fn notifications_get_no_reply() {
    let mut shim = Shim::start("test_proto_notify");
    writeln!(shim.stdin, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
    // The next answer must be for the next request, not for the notification.
    let r = shim.modern("server/discover", json!({}));
    assert!(r["result"].is_object(), "{r}");
}

mod tools {
    use super::*;
    use async_trait::async_trait;
    use strands_core::tool::{Tool, ToolContext, ToolOutput};
    use strands_core::types::tools::ToolSpec;
    use strands_core::StrandsError;

    struct Echo(&'static str);

    #[async_trait]
    impl Tool for Echo {
        fn name(&self) -> &str {
            self.0
        }
        fn spec(&self) -> ToolSpec {
            ToolSpec::new(self.0, "echo the input", json!({"type": "object"}))
        }
        async fn invoke(&self, input: Value, _: &ToolContext) -> Result<ToolOutput, StrandsError> {
            Ok(ToolOutput::success(input))
        }
    }

    fn start(name: &str) -> Shim {
        let bridge = Bridge::builder(name)
            .tool(Echo("zeta"))
            .tool(Echo("alpha"))
            .tool(Echo("mid"))
            .build();
        let port = bridge.port();
        bridge.spawn();
        let client = BridgeClient::new(port);
        for _ in 0..50 {
            if client.call(&BridgeRequest::Ping).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let mut child = Command::new(env!("CARGO_BIN_EXE_strands-claude-mcp-shim"))
            .args(["--name", name, "--port", &port.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Shim { child, stdin, stdout, next_id: 1 }
    }

    /// Hosts cache the tool list; an order that changes per process reads
    /// as a changed list on every launch.
    #[test]
    fn tools_are_listed_in_a_stable_order() {
        let mut shim = start("test_proto_tool_order");
        let r = shim.modern("tools/list", json!({}));
        let names: Vec<&str> = r["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["alpha", "mid", "zeta"], "{r}");
        assert_eq!(r["result"]["cacheScope"], "public");
    }

    #[test]
    fn object_results_come_back_structured_as_well_as_text() {
        let mut shim = start("test_proto_structured");
        let r = shim.modern(
            "tools/call",
            json!({ "name": "alpha", "arguments": { "ok": true } }),
        );
        let result = &r["result"];
        assert_eq!(result["resultType"], "complete", "{r}");
        assert_eq!(result["structuredContent"], json!({ "ok": true }));
        assert_eq!(result["content"][0]["text"], r#"{"ok":true}"#);
    }
}
