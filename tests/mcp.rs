//! Drives the real `tephro-mcp` binary over stdio, the way an MCP client does.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::Duration;

use serde_json::{json, Value};

struct Server {
    child: Child,
    stdin: ChildStdin,
    out: BufReader<std::process::ChildStdout>,
    next: u64,
}

impl Server {
    fn start(vault: &std::path::Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tephro-mcp"))
            .arg(vault)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, out, next: 1 }
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next;
        self.next += 1;
        writeln!(self.stdin, "{}", json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})).unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.out.read_line(&mut line).unwrap();
        let v: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("bad reply {line:?}: {e}"));
        assert_eq!(v["id"], id, "{v}");
        v
    }

    fn notify(&mut self, method: &str) {
        writeln!(self.stdin, "{}", json!({"jsonrpc": "2.0", "method": method})).unwrap();
    }

    /// Call a tool; returns (decoded result, is_error).
    fn tool(&mut self, name: &str, args: Value) -> (Value, bool) {
        let v = self.request("tools/call", json!({"name": name, "arguments": args}));
        let r = &v["result"];
        let text = r["content"][0]["text"].as_str().unwrap().to_string();
        (serde_json::from_str(&text).unwrap_or(Value::String(text)), r["isError"].as_bool().unwrap())
    }
}

#[test]
fn full_session_over_stdio() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = Server::start(dir.path());

    let init = s.request("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}));
    assert_eq!(init["result"]["serverInfo"]["name"], "tephro");
    assert!(init["result"]["instructions"].as_str().unwrap().contains("exclude"));
    s.notify("notifications/initialized");

    let tools = s.request("tools/list", json!({}));
    let names: Vec<&str> = tools["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, [
        "recall", "resolve", "get", "remember", "forget", "feedback",
        "explain", "consolidate", "undo_consolidate", "ingest_dir", "ingest_git", "doctor",
    ]);

    let args = json!({"title": "Cabin trip", "body": "A rainy week at the lake cabin in July with Anna.", "op_id": "op-1", "when": "2025-07-10"});
    let (r, err) = s.tool("remember", args.clone());
    assert!(!err && r["relation"] == "new", "{r}");
    let id = r["id"].as_str().unwrap().to_string();
    let (r, _) = s.tool("remember", args);
    assert_eq!((r["relation"].as_str(), r["id"].as_str()), (Some("duplicate"), Some(id.as_str())));

    let (r, err) = s.tool("recall", json!({"query": "rainy week at the cabin with Anna", "conv": "c1"}));
    assert!(!err, "{r}");
    assert_eq!(r["items"][0]["id"], id.as_str());
    assert_eq!(r["items"][0]["kind"], "data");
    assert!(!r["items"][0]["why"].as_array().unwrap().is_empty());
    let turn = r["turn_id"].as_str().unwrap().to_string();
    let (r, err) = s.tool("feedback", json!({"turn_id": turn, "used": [id]}));
    assert!(!err && r["ok"] == true, "{r}");

    // An edit made outside Tephro is visible on the next call.
    std::fs::write(dir.path().join("outside.md"), "---\nid: outside\n---\n# Outside\nZebra quartz lantern.\n").unwrap();
    let mut found = false;
    for _ in 0..40 {
        let (r, _) = s.tool("recall", json!({"query": "zebra quartz lantern"}));
        if r["items"][0]["id"] == "outside" {
            found = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(found, "external note not picked up");

    // A second server on the same vault is refused while this one runs.
    let second = Command::new(env!("CARGO_BIN_EXE_tephro-mcp")).arg(dir.path()).stdin(Stdio::null()).stderr(Stdio::piped()).output().unwrap();
    assert!(!second.status.success());
    assert!(String::from_utf8_lossy(&second.stderr).contains("already open"));

    let (r, err) = s.tool("forget", json!({"id": id}));
    assert!(!err && r["purged_from"].as_array().unwrap().iter().any(|p| p == "vault_file"), "{r}");
    let (r, _) = s.tool("get", json!({"ids": [id]}));
    assert!(r[0]["text"].is_null());

    let (r, err) = s.tool("recall", json!({"query": "x", "type": "nonsense"}));
    assert!(err && r.as_str().unwrap().contains("unknown type"));
    let unknown = s.request("does/not/exist", json!({}));
    assert_eq!(unknown["error"]["code"], -32601);

    drop(s.stdin);
    let status = s.child.wait().unwrap();
    assert!(status.success());
    // After a clean exit the vault can be opened again.
    let again = Command::new(env!("CARGO_BIN_EXE_tephro-mcp")).arg(dir.path()).stdin(Stdio::null()).output().unwrap();
    assert!(again.status.success());
}
