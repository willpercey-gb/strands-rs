//! Standalone MCP server that an agent CLI spawns. Answers MCP over stdio and
//! forwards everything that needs the host application (tools, instructions,
//! skills) to its in-process bridge over TCP.
//!
//! Speaks both eras of the protocol, because the clients on one machine do:
//!
//! - **2026-07-28 (stateless).** No handshake. Every request carries
//!   `io.modelcontextprotocol/protocolVersion` and `clientCapabilities` in
//!   `params._meta`; `server/discover` describes the server. This is the only
//!   era in which the skills extension is defined.
//! - **Handshake era (2024-11-05 … 2025-11-25).** The client opens with
//!   `initialize`, which fixes the version for the life of this process.
//!
//! The era is chosen by how the client opens, as the spec's stdio probe has
//! it: `server/discover` or a request carrying a `_meta` version is served
//! statelessly; `initialize` selects the handshake era.
//!
//! Logs to stderr only. Stdout is the protocol channel and any stray bytes
//! break the host parser.

use std::io::{self, BufRead, BufReader, Write};

use serde_json::{json, Map, Value};
use strands_claude_mcp::{
    BridgeClient, BridgeRequest, CallToolParams, SkillDoc, LEGACY_PROTOCOL_VERSIONS,
    MCP_PROTOCOL_VERSION, SKILLS_EXTENSION,
};

const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CLIENT_CAPS: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

/// JSON-RPC and MCP error codes.
const INVALID_PARAMS: i64 = -32602;
const METHOD_NOT_FOUND: i64 = -32601;
const INTERNAL_ERROR: i64 = -32603;
const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;

/// How long a client may cache a list or a read.
///
/// Everything this server lists is fixed for the life of the host app, and
/// changes only when it restarts or updates, so a few minutes costs nothing
/// in freshness and spares a round-trip per turn. `public`: nothing here
/// differs by user.
const TTL_MS: u64 = 5 * 60 * 1000;
const CACHE_SCOPE: &str = "public";

fn main() {
    let args = parse_args();

    eprintln!(
        "strands-claude-mcp-shim starting: name={} port={}",
        args.name, args.port
    );

    let client = BridgeClient::new(args.port);

    // Best-effort handshake. If the bridge isn't up, we'll surface the failure
    // when the first real call comes in. Keep startup non-blocking.
    if let Err(e) = client.call(&BridgeRequest::Ping) {
        eprintln!("strands-claude-mcp-shim: bridge ping failed: {e}");
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut reader = BufReader::new(stdin.lock());
    let mut line = String::new();
    let mut server = Server {
        args,
        client,
        legacy_version: None,
    };

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break, // host closed stdin
            Ok(_) => {}
            Err(e) => {
                eprintln!("strands-claude-mcp-shim: stdin read error: {e}");
                break;
            }
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("strands-claude-mcp-shim: invalid JSON-RPC: {e}");
                continue;
            }
        };
        if let Some(response) = server.dispatch(&msg) {
            if let Err(e) = writeln!(stdout, "{response}") {
                eprintln!("strands-claude-mcp-shim: stdout write failed: {e}");
                break;
            }
            let _ = stdout.flush();
        }
    }
    eprintln!("strands-claude-mcp-shim: exiting");
}

#[derive(Debug, Clone)]
struct Args {
    name: String,
    port: u16,
}

fn parse_args() -> Args {
    let mut name = String::new();
    let mut port: u16 = 0;

    let mut iter = std::env::args().skip(1);
    while let Some(a) = iter.next() {
        match a.as_str() {
            "--name" => {
                if let Some(v) = iter.next() {
                    name = v;
                }
            }
            "--port" => {
                if let Some(v) = iter.next() {
                    port = v.parse().unwrap_or(0);
                }
            }
            _ => {}
        }
    }
    if name.is_empty() {
        name = "strands".to_string();
    }
    if port == 0 {
        port = strands_claude_mcp::port_for(&name);
    }
    Args { name, port }
}

type RpcResult = Result<Value, (i64, String, Option<Value>)>;

fn err(code: i64, message: impl Into<String>) -> (i64, String, Option<Value>) {
    (code, message.into(), None)
}

struct Server {
    args: Args,
    client: BridgeClient,
    /// Set by `initialize`. A handshake-era client sends no `_meta` version on
    /// its requests, so this is what tells such a request apart from a
    /// stateless one that forgot its version.
    legacy_version: Option<String>,
}

impl Server {
    /// Returns Some(serialized response) for requests, None for notifications.
    fn dispatch(&mut self, msg: &Value) -> Option<String> {
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        // Notifications have no `id` and get no response. That includes
        // `notifications/initialized` and `notifications/cancelled`, neither
        // of which this synchronous server has anything to do about.
        id.as_ref()?;

        let result = if method == "initialize" {
            Ok(self.initialize(&params))
        } else {
            self.check_version(&params)
                .and_then(|()| self.handle(method, &params))
        };

        let envelope = match result {
            Ok(mut value) => {
                self.stamp(&mut value);
                json!({ "jsonrpc": "2.0", "id": id, "result": value })
            }
            Err((code, message, data)) => {
                let mut error = json!({ "code": code, "message": message });
                if let Some(data) = data {
                    error["data"] = data;
                }
                json!({ "jsonrpc": "2.0", "id": id, "error": error })
            }
        };
        Some(envelope.to_string())
    }

    /// The stateless revision's per-request version rule.
    ///
    /// A request with a `_meta` version must name one we speak, or the client
    /// is told which we do and retries. A request without one is only
    /// acceptable from a client that already went through `initialize`.
    fn check_version(&self, params: &Value) -> Result<(), (i64, String, Option<Value>)> {
        let meta = params.get("_meta");
        match meta.and_then(|m| m.get(META_VERSION)).and_then(Value::as_str) {
            Some(v) if v == MCP_PROTOCOL_VERSION => {
                if meta.and_then(|m| m.get(META_CLIENT_CAPS)).is_none() {
                    return Err(err(INVALID_PARAMS, format!("missing _meta.{META_CLIENT_CAPS}")));
                }
                Ok(())
            }
            Some(v) => Err((
                UNSUPPORTED_PROTOCOL_VERSION,
                "Unsupported protocol version".into(),
                Some(json!({ "supported": supported_versions(), "requested": v })),
            )),
            None if self.legacy_version.is_some() => Ok(()),
            None => Err(err(
                INVALID_PARAMS,
                format!("missing _meta.{META_VERSION} (or call initialize first)"),
            )),
        }
    }

    fn handle(&self, method: &str, params: &Value) -> RpcResult {
        match method {
            "server/discover" => Ok(self.discover()),
            // Gone from the stateless revision, still part of the handshake
            // one. Answering it costs nothing either way.
            "ping" => Ok(json!({})),
            "tools/list" => self.list_tools(),
            "tools/call" => call_tool(params, &self.client),
            "resources/list" => self.list_resources(),
            "resources/read" => self.read_resource(params),
            "resources/templates/list" => Ok(json!({
                "resourceTemplates": [],
                "ttlMs": TTL_MS,
                "cacheScope": CACHE_SCOPE,
            })),
            "skills/list" => self.list_skills(),
            "skills/get" => self.get_skill(params),
            _ => Err(err(METHOD_NOT_FOUND, format!("method not found: {method}"))),
        }
    }

    /// Fields every result carries in the stateless revision. Extra fields
    /// are ignored by handshake-era clients, so they are added regardless.
    fn stamp(&self, value: &mut Value) {
        if let Some(map) = value.as_object_mut() {
            map.entry("resultType").or_insert(json!("complete"));
            let meta = map.entry("_meta").or_insert_with(|| json!({}));
            if let Some(meta) = meta.as_object_mut() {
                meta.insert(META_SERVER_INFO.into(), self.server_info());
            }
        }
    }

    fn server_info(&self) -> Value {
        json!({ "name": self.args.name, "version": env!("CARGO_PKG_VERSION") })
    }

    fn capabilities(&self) -> Value {
        // Advertised even with no skills: the extension is about the
        // methods, and an empty list is a truthful answer.
        json!({
            "tools": {},
            "resources": {},
            "extensions": { SKILLS_EXTENSION: {} },
        })
    }

    /// Server-level guidance, when the host set any. Fetched rather than
    /// passed as argv so the host can change the text without re-registering
    /// the server: the registration only carries `--name` and `--port`.
    ///
    /// A bridge that is unreachable or too old to know the request simply
    /// yields none: discovery must still succeed, or the client loses the
    /// whole server over an optional field.
    fn instructions(&self) -> Option<String> {
        let value = self.client.call(&BridgeRequest::Instructions).ok()?;
        value
            .as_str()
            .filter(|t| !t.trim().is_empty())
            .map(str::to_string)
    }

    fn discover(&self) -> Value {
        let mut result = json!({
            "supportedVersions": supported_versions(),
            "capabilities": self.capabilities(),
            "ttlMs": TTL_MS,
            "cacheScope": CACHE_SCOPE,
        });
        if let Some(text) = self.instructions() {
            result["instructions"] = json!(text);
        }
        result
    }

    /// Handshake-era opening. Agrees the client's version when we speak it,
    /// and otherwise offers our newest handshake-era one, which the client
    /// may accept or disconnect over. That is the negotiation the era defined.
    fn initialize(&mut self, params: &Value) -> Value {
        let requested = params.get("protocolVersion").and_then(Value::as_str);
        let version = requested
            .filter(|v| LEGACY_PROTOCOL_VERSIONS.contains(v))
            .unwrap_or(LEGACY_PROTOCOL_VERSIONS[0])
            .to_string();
        self.legacy_version = Some(version.clone());

        let mut result = json!({
            "protocolVersion": version,
            "capabilities": self.capabilities(),
            "serverInfo": self.server_info(),
        });
        if let Some(text) = self.instructions() {
            result["instructions"] = json!(text);
        }
        result
    }

    fn list_tools(&self) -> RpcResult {
        let descriptors = self
            .client
            .call(&BridgeRequest::ListTools)
            .map_err(|e| err(INTERNAL_ERROR, e))?;
        let tools: Vec<Value> = descriptors
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(mcp_tool)
            .collect();
        Ok(json!({ "tools": tools, "ttlMs": TTL_MS, "cacheScope": CACHE_SCOPE }))
    }

    /// The bridge's skills. A bridge too old to know the request has none,
    /// which is the truth as far as any client is concerned.
    fn skills(&self) -> Result<Vec<SkillDoc>, (i64, String, Option<Value>)> {
        match self.client.call(&BridgeRequest::Skills) {
            Ok(value) => serde_json::from_value(value)
                .map_err(|e| err(INTERNAL_ERROR, format!("bridge sent unreadable skills: {e}"))),
            Err(e) if e.contains("invalid request") => Ok(Vec::new()),
            Err(e) => Err(err(INTERNAL_ERROR, e)),
        }
    }

    fn list_skills(&self) -> RpcResult {
        let skills: Vec<Value> = self.skills()?.iter().map(SkillDoc::manifest).collect();
        Ok(json!({ "skills": skills, "ttlMs": TTL_MS, "cacheScope": CACHE_SCOPE }))
    }

    fn get_skill(&self, params: &Value) -> RpcResult {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .ok_or_else(|| err(INVALID_PARAMS, "missing uri"))?;
        let skill = self
            .skills()?
            .into_iter()
            .find(|s| s.uri == uri)
            .ok_or_else(|| err(INVALID_PARAMS, format!("No skill is served at {uri}")))?;
        Ok(json!({ "skill": skill.manifest(), "ttlMs": TTL_MS, "cacheScope": CACHE_SCOPE }))
    }

    /// Skill files are this server's only resources.
    ///
    /// Listed as ordinary resources too, so a client without the skills
    /// extension can still find and read the guidance, which is the whole
    /// point of serving it here.
    fn list_resources(&self) -> RpcResult {
        let resources: Vec<Value> = self.skills()?.iter().map(SkillDoc::resource).collect();
        Ok(json!({ "resources": resources, "ttlMs": TTL_MS, "cacheScope": CACHE_SCOPE }))
    }

    fn read_resource(&self, params: &Value) -> RpcResult {
        let uri = params
            .get("uri")
            .and_then(Value::as_str)
            .ok_or_else(|| err(INVALID_PARAMS, "missing uri"))?;
        let skill = self
            .skills()?
            .into_iter()
            .find(|s| s.uri == uri)
            .ok_or_else(|| err(INVALID_PARAMS, format!("Resource not found: {uri}")))?;
        Ok(json!({
            "contents": [{
                "uri": skill.uri,
                "mimeType": strands_claude_mcp::skills::SKILL_MIME,
                "text": skill.text,
            }],
            "ttlMs": TTL_MS,
            "cacheScope": CACHE_SCOPE,
        }))
    }
}

/// Every version this server answers, newest first.
fn supported_versions() -> Vec<&'static str> {
    std::iter::once(MCP_PROTOCOL_VERSION)
        .chain(LEGACY_PROTOCOL_VERSIONS.iter().copied())
        .collect()
}

/// Bridge `ToolDescriptor` → MCP `Tool`.
fn mcp_tool(d: &Value) -> Value {
    let mut tool = Map::new();
    tool.insert("name".into(), d.get("name").cloned().unwrap_or(Value::Null));
    // The display name. MCP reads a top-level `title` before the annotation
    // one, and older clients only know the annotation, so it goes in both.
    if let Some(title) = d.pointer("/annotations/title").filter(|t| t.is_string()) {
        tool.insert("title".into(), title.clone());
    }
    tool.insert(
        "description".into(),
        d.get("description").cloned().unwrap_or(Value::Null),
    );
    tool.insert(
        "inputSchema".into(),
        d.get("input_schema")
            .cloned()
            .unwrap_or(json!({"type": "object"})),
    );
    // Only emit the optional fields when present: MCP treats a missing
    // annotation as "unknown", which is not the same as a false one.
    if let Some(schema) = d.get("output_schema").filter(|v| !v.is_null()) {
        tool.insert("outputSchema".into(), schema.clone());
    }
    if let Some(annotations) = d.get("annotations").filter(|v| !v.is_null()) {
        tool.insert("annotations".into(), annotations.clone());
    }
    Value::Object(tool)
}

fn call_tool(params: &Value, client: &BridgeClient) -> RpcResult {
    let name = params
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| err(INVALID_PARAMS, "missing tool name"))?
        .to_string();
    let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);

    let result_value = client
        .call(&BridgeRequest::CallTool {
            params: CallToolParams { name, arguments },
            // Filled in by `BridgeClient::call` from this process's identity.
            caller: None,
        })
        .map_err(|e| err(INTERNAL_ERROR, e))?;

    let is_error = result_value
        .get("is_error")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let content = result_value.get("content").cloned().unwrap_or(Value::Null);

    // A tool that produced an image can have it returned as one, by including
    // `image: {path, mime}` in its result. The client is multimodal, so an
    // attached image is looked at, where a path is only read if the model
    // decides to.
    //
    // The shim reads the file itself: it runs on the same host as the tool,
    // so the bytes never cross the bridge and a tool only has to name a file
    // it has already written.
    let mut content = content;
    let mut image_block = None;
    let mut image_problem = None;
    if let Some(spec) = content
        .as_object_mut()
        .and_then(|o| o.remove("image"))
        .filter(|v| !v.is_null())
    {
        match inline_image(&spec) {
            Ok(block) => image_block = Some(block),
            Err(why) => image_problem = Some(why),
        }
    }

    // A JSON object result is also returned as `structuredContent`, which a
    // client can use without parsing text, and which MCP requires whenever a
    // tool declares an `outputSchema`. The text block below carries the same
    // JSON for clients that only read text.
    let structured = content.is_object().then(|| content.clone());

    // Pack the JSON content into MCP's text content block. If the tool
    // returned a string we pass it through unquoted; otherwise we serialize.
    let mut text = match content {
        Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_else(|_| "<unserializable>".to_string()),
    };
    if let Some(why) = image_problem {
        text.push_str(&format!("\n(the image was not attached: {why})"));
    }

    let mut blocks = vec![json!({ "type": "text", "text": text })];
    blocks.extend(image_block);

    let mut result = json!({
        "content": blocks,
        "isError": is_error,
    });
    if let Some(structured) = structured {
        result["structuredContent"] = structured;
    }
    Ok(result)
}

/// Biggest image worth attaching.
///
/// Beyond this an attachment costs more context than it earns, and the path
/// stays in the text block for a caller that wants it.
const MAX_INLINE_IMAGE: u64 = 4 * 1024 * 1024;

/// Turn `{"path": "...", "mime": "image/png"}` into an MCP image block.
///
/// Errors are returned as a sentence rather than failing the call: the tool
/// did its work, and losing the result because the picture could not be
/// attached would be a worse trade than saying so.
fn inline_image(spec: &Value) -> Result<Value, String> {
    use base64::Engine as _;

    let path = spec
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "no `path` in the image".to_string())?;
    let mime = spec
        .get("mime")
        .and_then(Value::as_str)
        .unwrap_or("image/png");

    let size = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat {path}: {e}"))?
        .len();
    if size > MAX_INLINE_IMAGE {
        return Err(format!(
            "{size} bytes is over the {MAX_INLINE_IMAGE}-byte inline limit; read {path} instead"
        ));
    }

    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    Ok(json!({
        "type": "image",
        "data": base64::engine::general_purpose::STANDARD.encode(bytes),
        "mimeType": mime,
    }))
}

#[cfg(test)]
mod image_tests {
    use super::*;

    fn temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("strands-shim-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).expect("write temp file");
        path
    }

    #[test]
    fn a_file_becomes_a_base64_image_block() {
        let path = temp_file("ok.png", b"\x89PNG\r\n\x1a\n");
        let block = inline_image(&json!({ "path": path, "mime": "image/png" })).expect("block");
        assert_eq!(block["type"], "image");
        assert_eq!(block["mimeType"], "image/png");
        assert_eq!(block["data"], "iVBORw0KGgo=");
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn the_mime_type_defaults_to_png() {
        let path = temp_file("default.png", b"x");
        let block = inline_image(&json!({ "path": path })).expect("block");
        assert_eq!(block["mimeType"], "image/png");
        std::fs::remove_file(path).ok();
    }

    /// Failures come back as a sentence so the caller can keep the tool's own
    /// result; none of them should panic or fail the call.
    #[test]
    fn problems_are_described_not_raised() {
        assert!(inline_image(&json!({})).unwrap_err().contains("no `path`"));
        let missing = inline_image(&json!({ "path": "/nope/not/here.png" })).unwrap_err();
        assert!(missing.contains("cannot stat"), "{missing}");
    }

    #[test]
    fn an_oversized_file_is_left_as_a_path() {
        let path = temp_file("big.png", &vec![0u8; (MAX_INLINE_IMAGE + 1) as usize]);
        let err = inline_image(&json!({ "path": path })).unwrap_err();
        assert!(err.contains("inline limit"), "{err}");
        std::fs::remove_file(path).ok();
    }
}
