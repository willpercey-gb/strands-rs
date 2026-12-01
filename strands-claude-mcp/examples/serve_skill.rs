//! Run a bridge serving one skill until killed, for pointing a real MCP
//! client at the shim: `cargo run --example serve_skill -- <name> <SKILL.md>`.

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().expect("server name");
    let path = args.next().expect("path to SKILL.md");
    let text = std::fs::read_to_string(&path).expect("readable SKILL.md");
    let doc = strands_claude_mcp::SkillDoc::parse(text).expect("valid skill");
    let bridge = strands_claude_mcp::Bridge::builder(&name)
        .instructions("Test server.")
        .skill(doc)
        .build();
    eprintln!("serving `{name}` on port {}", bridge.port());
    bridge.spawn();
    loop {
        std::thread::park();
    }
}
