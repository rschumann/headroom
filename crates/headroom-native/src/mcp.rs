//! Standards-compliant stdio JSON-RPC 2.0 MCP server for native Rust Headroom.
//!
//! Exposes the exact 3 tools defined by `headroom-ai[mcp]`:
//! - `headroom_compress`
//! - `headroom_retrieve`
//! - `headroom_stats`
//!
//! Zero Python, zero Docker, zero TCP ports, 0% idle CPU while blocked on stdin.

use std::io::{BufRead, Write};

use anyhow::Result;
use serde_json::{json, Value};

use crate::engine::{ContentHint, NativeHeadroomEngine, RetrieveOutput};

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";

pub fn serve_stdio<R: BufRead, W: Write>(
    engine: &mut NativeHeadroomEngine,
    mut reader: R,
    mut writer: W,
) -> Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => handle_request(engine, &req),
            Err(err) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": format!("Parse error: {err}")
                }
            })),
        };

        if let Some(resp) = response {
            let encoded = serde_json::to_string(&resp)?;
            writeln!(writer, "{encoded}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

pub fn handle_request(engine: &mut NativeHeadroomEngine, req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(Value::Null);

    // JSON-RPC notifications omit `id` and expect no reply.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap_or(Value::Null);

    match method {
        "initialize" => {
            let client_version = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": client_version,
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": "headroom",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }))
        }
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": tool_definitions()
            }
        })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            Some(dispatch_tool(engine, id, name, &args))
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}")
            }
        })),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "headroom_compress",
            "description": "Compress content to save context window space. Use this on large tool outputs, file contents, search results, or any content you want to shrink before reasoning over it. The original is stored and can be retrieved later via mcp__headroom__headroom_retrieve. Returns compressed text + a hash for retrieval.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The content to compress. Can be any text: file contents, JSON, search results, logs, code, etc."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional query or focus keywords to bias relevance scoring."
                    }
                },
                "required": ["content"]
            }
        },
        {
            "name": "headroom_retrieve",
            "description": "Retrieve original uncompressed content by hash. Use this when you need full details from previously compressed content. The hash comes from headroom_compress results or from compression markers like [N items compressed... hash=abc123].",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hash": {
                        "type": "string",
                        "description": "Hash key from compression (e.g., 'abc123' from hash=abc123)"
                    }
                },
                "required": ["hash"]
            }
        },
        {
            "name": "headroom_stats",
            "description": "Show compression statistics for this session: total compressions, tokens saved, estimated cost savings, and recent compression events.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    ])
}

fn dispatch_tool(
    engine: &mut NativeHeadroomEngine,
    id: Value,
    name: &str,
    args: &Value,
) -> Value {
    match name {
        "headroom_compress" => {
            let Some(content) = args.get("content").and_then(Value::as_str) else {
                return tool_error(id, "Missing required string parameter: content");
            };
            let query = args.get("query").and_then(Value::as_str).unwrap_or("");
            let out = engine.compress(content, ContentHint::Auto, query);
            tool_json_result(id, &out, false)
        }
        "headroom_retrieve" => {
            let Some(hash) = args.get("hash").and_then(Value::as_str) else {
                return tool_error(id, "Missing required string parameter: hash");
            };
            let out = engine.retrieve(hash);
            let is_err = matches!(out, RetrieveOutput::Missing { .. });
            tool_json_result(id, &out, is_err)
        }
        "headroom_stats" => {
            let out = engine.stats();
            tool_json_result(id, &out, false)
        }
        unknown => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32602,
                "message": format!("Unknown tool: {unknown}")
            }
        }),
    }
}

fn tool_json_result<T: serde::Serialize>(id: Value, payload: &T, is_error: bool) -> Value {
    let text = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": text
                }
            ],
            "isError": is_error
        }
    })
}

fn tool_error(id: Value, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": json!({ "error": message }).to_string()
                }
            ],
            "isError": true
        }
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use tempfile::tempdir;

    use super::*;
    use crate::engine::DEFAULT_TOKENIZER_MODEL;

    #[test]
    fn mcp_stdio_full_roundtrip() {
        let dir = tempdir().unwrap();
        let mut engine = NativeHeadroomEngine::open(
            dir.path().join("ccr.db"),
            dir.path().join("stats.jsonl"),
            DEFAULT_TOKENIZER_MODEL,
        )
        .unwrap();

        let payload: Vec<Value> = (0..50)
            .map(|i| json!({ "id": i, "status": "ok", "msg": format!("row {i} payload data") }))
            .collect();
        let big_json = serde_json::to_string_pretty(&payload).unwrap();

        let init = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "test", "version": "1.0" } }
        });
        let notify = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        let list = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" });
        let compress = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "headroom_compress", "arguments": { "content": big_json } }
        });

        let input = format!("{init}\n{notify}\n{list}\n{compress}\n");
        let mut output = Vec::new();
        serve_stdio(&mut engine, Cursor::new(input.as_bytes()), &mut output).unwrap();

        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3, "notifications must not produce responses");
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "headroom");

        let tools = lines[1]["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 3);
        assert_eq!(tools[0]["name"], "headroom_compress");
        assert_eq!(tools[1]["name"], "headroom_retrieve");
        assert_eq!(tools[2]["name"], "headroom_stats");

        let compress_text = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
        let compress_val: Value = serde_json::from_str(compress_text).unwrap();
        let hash = compress_val["hash"].as_str().unwrap().to_string();
        assert!(compress_val["tokens_saved"].as_u64().unwrap() > 0);

        // Retrieve & stats follow-up
        let retrieve = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "headroom_retrieve", "arguments": { "hash": hash } }
        });
        let stats = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "headroom_stats", "arguments": {} }
        });
        let mut output2 = Vec::new();
        serve_stdio(
            &mut engine,
            Cursor::new(format!("{retrieve}\n{stats}\n").as_bytes()),
            &mut output2,
        )
        .unwrap();
        let lines2: Vec<Value> = String::from_utf8(output2)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines2.len(), 2);
        let ret_val: Value =
            serde_json::from_str(lines2[0]["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(ret_val["original_content"].as_str().unwrap(), big_json);

        let stats_val: Value =
            serde_json::from_str(lines2[1]["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(stats_val["compressions"], 1);
        assert_eq!(stats_val["retrievals"], 1);
        assert_eq!(stats_val["mode"], "native-rust");
    }
}
