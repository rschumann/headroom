//! Native Rust Headroom compression engine + SQLite CCR store + cross-session stats.
//!
//! Zero Python, zero Docker, zero ONNX Runtime, zero open TCP ports.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use headroom_core::ccr::backends::SqliteCcrStore;
use headroom_core::ccr::{compute_key, CcrStore};
use headroom_core::tokenizer::get_tokenizer;
use headroom_core::transforms::smart_crusher::{SmartCrusher, SmartCrusherConfig};
use headroom_core::transforms::{
    detect_content_type, is_diff, ContentType, DiffCompressor, DiffCompressorConfig,
    LogCompressor, LogCompressorConfig, SearchCompressor, SearchCompressorConfig, TextCrusher,
    TextCrusherConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Session-scoped CCR TTL (1 hour), matching Python Headroom MCP server.
pub const DEFAULT_CCR_TTL_SECONDS: u64 = 3600;
/// Window for aggregating shared JSONL stats across MCP/CLI processes (2 hours).
pub const SESSION_WINDOW_SECONDS: u64 = 7200;
/// Default tokenizer model for reporting token counts (OpenAI tiktoken BPE).
pub const DEFAULT_TOKENIZER_MODEL: &str = "gpt-4o";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentHint {
    Auto,
    Json,
    Diff,
    Log,
    Search,
    Text,
}

impl ContentHint {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "json" | "json_array" => Some(Self::Json),
            "diff" | "git_diff" => Some(Self::Diff),
            "log" | "logs" | "build" => Some(Self::Log),
            "search" | "grep" => Some(Self::Search),
            "text" | "prose" | "markdown" | "code" => Some(Self::Text),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionEvent {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub savings_percent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    pub timestamp: u64,
    pub pid: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressOutput {
    pub compressed: String,
    pub hash: String,
    pub original_tokens: usize,
    pub compressed_tokens: usize,
    pub tokens_saved: usize,
    pub savings_percent: f64,
    pub content_type: String,
    pub transforms: Vec<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RetrieveOutput {
    Found {
        hash: String,
        source: String,
        original_content: String,
    },
    Missing {
        error: String,
        hash: String,
        hint: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatsOutput {
    pub mode: String,
    pub version: String,
    pub session_duration_seconds: u64,
    pub compressions: u64,
    pub retrievals: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_tokens_saved: u64,
    pub savings_percent: f64,
    pub estimated_cost_saved_usd: f64,
    pub store_entries: usize,
    pub store_path: String,
    pub recent_events: Vec<CompressionEvent>,
}

/// Resolve the default workspace directory (`$HEADROOM_WORKSPACE_DIR` or `~/.headroom`).
pub fn resolve_workspace_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("HEADROOM_WORKSPACE_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
    {
        return PathBuf::from(home).join(".headroom");
    }
    std::env::temp_dir().join("headroom")
}

pub fn default_store_path() -> PathBuf {
    resolve_workspace_dir().join("ccr.db")
}

pub fn default_stats_path() -> PathBuf {
    resolve_workspace_dir().join("session_stats.jsonl")
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

/// Normalize a retrieval key — accepts bare hash (`abc123...`) or `<<ccr:abc123...>>`.
pub fn normalize_ccr_hash(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix("<<ccr:")
        .and_then(|s| s.strip_suffix(">>"))
    {
        return inner.split_whitespace().next().unwrap_or("").to_string();
    }
    if let Some(after) = trimmed.strip_prefix("hash=") {
        return after.trim().to_string();
    }
    trimmed.to_string()
}

pub struct NativeHeadroomEngine {
    store: SqliteCcrStore,
    stats_path: PathBuf,
    model: String,
    started_at: u64,
    session_compressions: u64,
    session_retrievals: u64,
    session_input_tokens: u64,
    session_output_tokens: u64,
    session_tokens_saved: u64,
    session_events: Vec<CompressionEvent>,
}

impl NativeHeadroomEngine {
    pub fn open(
        store_path: impl AsRef<Path>,
        stats_path: impl AsRef<Path>,
        model: impl Into<String>,
    ) -> Result<Self> {
        let store_path = store_path.as_ref();
        if let Some(parent) = store_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create headroom store dir {}", parent.display())
            })?;
        }
        let stats_path = stats_path.as_ref().to_path_buf();
        if let Some(parent) = stats_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let store = SqliteCcrStore::open(store_path, DEFAULT_CCR_TTL_SECONDS)
            .with_context(|| format!("failed to open SQLite CCR store {}", store_path.display()))?;
        Ok(Self {
            store,
            stats_path,
            model: model.into(),
            started_at: now_unix_secs(),
            session_compressions: 0,
            session_retrievals: 0,
            session_input_tokens: 0,
            session_output_tokens: 0,
            session_tokens_saved: 0,
            session_events: Vec::new(),
        })
    }

    #[allow(dead_code)]
    pub fn store_path(&self) -> &Path {
        self.store.path()
    }

    pub fn compress(&mut self, content: &str, hint: ContentHint, query: &str) -> CompressOutput {
        let content_type = classify_content(content, hint);
        let (compressed, transforms, secondary_key) =
            self.run_compressors(content, content_type, query);

        let tokenizer = get_tokenizer(&self.model);
        let original_tokens = tokenizer.count_text(content);
        let compressed_tokens = tokenizer.count_text(&compressed);
        let tokens_saved = original_tokens.saturating_sub(compressed_tokens);
        let savings_percent = if original_tokens > 0 {
            round1((tokens_saved as f64 / original_tokens as f64) * 100.0)
        } else {
            0.0
        };

        // Store original under canonical BLAKE3 24-char hash (and any transform-minted key)
        let hash = compute_key(content.as_bytes());
        self.store.put(&hash, content);
        if let Some(extra_key) = secondary_key {
            if !extra_key.is_empty() && extra_key != hash {
                self.store.put(&extra_key, content);
            }
        }

        let strategy = if transforms.is_empty() {
            "passthrough".to_string()
        } else {
            transforms.join(", ")
        };

        self.record_compression(original_tokens, compressed_tokens, savings_percent, strategy);

        CompressOutput {
            compressed,
            note: format!(
                "Original stored with hash={hash}. Use mcp__headroom__headroom_retrieve to get full content later."
            ),
            hash,
            original_tokens,
            compressed_tokens,
            tokens_saved,
            savings_percent,
            content_type: content_type.as_str().to_string(),
            transforms,
        }
    }

    pub fn retrieve(&mut self, raw_hash: &str) -> RetrieveOutput {
        let hash = normalize_ccr_hash(raw_hash);
        if hash.is_empty() {
            return RetrieveOutput::Missing {
                error: "Empty hash provided.".to_string(),
                hash,
                hint: "Pass the hash returned by headroom_compress or a <<ccr:HASH>> marker."
                    .to_string(),
            };
        }

        if let Some(original_content) = self.store.get(&hash) {
            self.record_retrieval(&hash);
            return RetrieveOutput::Found {
                hash,
                source: "local".to_string(),
                original_content,
            };
        }

        RetrieveOutput::Missing {
            error: "Content not found. It may have expired or the hash may be incorrect."
                .to_string(),
            hash,
            hint: "Re-read the source file or re-run the source command to regenerate fresh content."
                .to_string(),
        }
    }

    pub fn stats(&self) -> StatsOutput {
        let shared_events = self.read_shared_events();
        let (compressions, retrievals, input_tokens, output_tokens, tokens_saved, recent_events) =
            if !shared_events.is_empty() {
                let mut c = 0u64;
                let mut r = 0u64;
                let mut in_t = 0u64;
                let mut out_t = 0u64;
                let mut saved_t = 0u64;
                for evt in &shared_events {
                    match evt.kind.as_str() {
                        "compress" => {
                            c += 1;
                            let i = evt.input_tokens.unwrap_or(0) as u64;
                            let o = evt.output_tokens.unwrap_or(0) as u64;
                            in_t += i;
                            out_t += o;
                            saved_t += i.saturating_sub(o);
                        }
                        "retrieve" => {
                            r += 1;
                        }
                        _ => {}
                    }
                }
                let start = shared_events.len().saturating_sub(10);
                (c, r, in_t, out_t, saved_t, shared_events[start..].to_vec())
            } else {
                let start = self.session_events.len().saturating_sub(10);
                (
                    self.session_compressions,
                    self.session_retrievals,
                    self.session_input_tokens,
                    self.session_output_tokens,
                    self.session_tokens_saved,
                    self.session_events[start..].to_vec(),
                )
            };

        let savings_percent = if input_tokens > 0 {
            round1((tokens_saved as f64 / input_tokens as f64) * 100.0)
        } else {
            0.0
        };
        // Blended ~$3 / 1M input tokens (matches Python headroom MCP server)
        let estimated_cost_saved_usd = round4((tokens_saved as f64) * 3.0 / 1_000_000.0);

        StatsOutput {
            mode: "native-rust".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            session_duration_seconds: now_unix_secs().saturating_sub(self.started_at),
            compressions,
            retrievals,
            total_input_tokens: input_tokens,
            total_output_tokens: output_tokens,
            total_tokens_saved: tokens_saved,
            savings_percent,
            estimated_cost_saved_usd,
            store_entries: self.store.len(),
            store_path: self.store.path().display().to_string(),
            recent_events,
        }
    }

    fn run_compressors(
        &self,
        content: &str,
        content_type: ContentType,
        query: &str,
    ) -> (String, Vec<String>, Option<String>) {
        if content.trim().is_empty() {
            return (content.to_string(), Vec::new(), None);
        }

        match content_type {
            ContentType::JsonArray => {
                let crusher = SmartCrusher::new(SmartCrusherConfig::default());
                let res = crusher.crush(content, query, 0.0);
                if res.was_modified && res.compressed.len() < content.len() {
                    return (
                        res.compressed,
                        vec![format!("smart_crusher:{}", res.strategy)],
                        None,
                    );
                }
                if let Ok(parsed) = serde_json::from_str::<Value>(content) {
                    if let Ok(minified) = serde_json::to_string(&parsed) {
                        if minified.len() < content.len() {
                            return (minified, vec!["json_minifier".to_string()], None);
                        }
                    }
                }
                (content.to_string(), Vec::new(), None)
            }
            ContentType::GitDiff => {
                let mut cfg = DiffCompressorConfig::default();
                cfg.min_lines_for_ccr = 12;
                let compressor = DiffCompressor::new(cfg);
                let (res, _stats) =
                    compressor.compress_with_store(content, query, Some(&self.store));
                if res.compressed.len() < content.len() {
                    return (
                        res.compressed,
                        vec!["diff_compressor".to_string()],
                        res.cache_key,
                    );
                }
                (content.to_string(), Vec::new(), None)
            }
            ContentType::BuildOutput => {
                let mut cfg = LogCompressorConfig::default();
                cfg.min_lines_for_ccr = 20;
                let compressor = LogCompressor::new(cfg);
                let (res, _stats) = compressor.compress_with_store(content, 0.0, Some(&self.store));
                if res.compressed.len() < content.len() {
                    return (
                        res.compressed,
                        vec![format!("log_compressor:{}", res.format_detected.as_str())],
                        res.cache_key,
                    );
                }
                self.fallback_text_crush(content, query)
            }
            ContentType::SearchResults => {
                let mut cfg = SearchCompressorConfig::default();
                cfg.group_by_file = true;
                cfg.min_matches_for_ccr = 6;
                let compressor = SearchCompressor::new(cfg);
                let (res, _stats) =
                    compressor.compress_with_store(content, query, 0.0, Some(&self.store));
                if res.compressed.len() < content.len() {
                    return (
                        res.compressed,
                        vec!["search_compressor".to_string()],
                        res.cache_key,
                    );
                }
                (content.to_string(), Vec::new(), None)
            }
            ContentType::PlainText | ContentType::SourceCode | ContentType::Html => {
                self.fallback_text_crush(content, query)
            }
        }
    }

    fn fallback_text_crush(
        &self,
        content: &str,
        query: &str,
    ) -> (String, Vec<String>, Option<String>) {
        let crusher = TextCrusher::new(TextCrusherConfig::default());
        let res = crusher.compress(content, query, None);
        if res.compressed.len() < content.len() && res.kept_segments < res.total_segments {
            return (res.compressed, vec!["text_crusher".to_string()], None);
        }
        (content.to_string(), Vec::new(), None)
    }

    fn record_compression(
        &mut self,
        input_tokens: usize,
        output_tokens: usize,
        savings_percent: f64,
        strategy: String,
    ) {
        self.session_compressions += 1;
        self.session_input_tokens += input_tokens as u64;
        self.session_output_tokens += output_tokens as u64;
        self.session_tokens_saved += input_tokens.saturating_sub(output_tokens) as u64;
        let event = CompressionEvent {
            kind: "compress".to_string(),
            input_tokens: Some(input_tokens),
            output_tokens: Some(output_tokens),
            savings_percent: Some(savings_percent),
            strategy: Some(strategy),
            hash: None,
            timestamp: now_unix_secs(),
            pid: std::process::id(),
        };
        self.push_event(event);
    }

    fn record_retrieval(&mut self, hash: &str) {
        self.session_retrievals += 1;
        let prefix: String = hash.chars().take(12).collect();
        let event = CompressionEvent {
            kind: "retrieve".to_string(),
            input_tokens: None,
            output_tokens: None,
            savings_percent: None,
            strategy: None,
            hash: Some(prefix),
            timestamp: now_unix_secs(),
            pid: std::process::id(),
        };
        self.push_event(event);
    }

    fn push_event(&mut self, event: CompressionEvent) {
        self.append_shared_event(&event);
        self.session_events.push(event);
        if self.session_events.len() > 50 {
            let drain = self.session_events.len() - 50;
            self.session_events.drain(0..drain);
        }
    }

    fn append_shared_event(&self, event: &CompressionEvent) {
        let Ok(line) = serde_json::to_string(event) else {
            return;
        };
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.stats_path)
        {
            let _ = writeln!(file, "{line}");
        }
    }

    fn read_shared_events(&self) -> Vec<CompressionEvent> {
        let Ok(raw) = fs::read_to_string(&self.stats_path) else {
            return Vec::new();
        };
        let cutoff = now_unix_secs().saturating_sub(SESSION_WINDOW_SECONDS);
        let mut events = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(evt) = serde_json::from_str::<CompressionEvent>(trimmed) {
                if evt.timestamp >= cutoff {
                    events.push(evt);
                }
            }
        }
        events
    }
}

pub fn classify_content(content: &str, hint: ContentHint) -> ContentType {
    match hint {
        ContentHint::Json => return ContentType::JsonArray,
        ContentHint::Diff => return ContentType::GitDiff,
        ContentHint::Log => return ContentType::BuildOutput,
        ContentHint::Search => return ContentType::SearchResults,
        ContentHint::Text => return ContentType::PlainText,
        ContentHint::Auto => {}
    }

    let trimmed = content.trim();
    if trimmed.is_empty() {
        return ContentType::PlainText;
    }

    if is_diff(content) {
        return ContentType::GitDiff;
    }

    if (trimmed.starts_with('[') || trimmed.starts_with('{'))
        && serde_json::from_str::<Value>(trimmed).is_ok()
    {
        return ContentType::JsonArray;
    }

    detect_content_type(content).content_type
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn test_engine() -> (tempfile::TempDir, NativeHeadroomEngine) {
        let dir = tempdir().unwrap();
        let store_path = dir.path().join("ccr.db");
        let stats_path = dir.path().join("stats.jsonl");
        let engine =
            NativeHeadroomEngine::open(&store_path, &stats_path, DEFAULT_TOKENIZER_MODEL).unwrap();
        (dir, engine)
    }

    #[test]
    fn compresses_large_json_array_and_retrieves_exact_original() {
        let (_dir, mut engine) = test_engine();
        let items: Vec<Value> = (0..80)
            .map(|i| {
                serde_json::json!({
                    "id": i,
                    "service": "billing-worker",
                    "status": if i == 42 { "ERROR" } else { "OK" },
                    "message": format!("Processed routine invoice batch number {i} cleanly"),
                    "latency_ms": 12 + (i % 7),
                    "region": "eu-central-1"
                })
            })
            .collect();
        let original = serde_json::to_string_pretty(&items).unwrap();
        let out = engine.compress(&original, ContentHint::Auto, "ERROR");

        assert_eq!(out.content_type, "json_array");
        assert!(out.tokens_saved > 0, "expected token savings, got {out:?}");
        assert!(out.savings_percent > 30.0, "expected >30% savings, got {out:?}");
        assert_eq!(out.hash.len(), 24);

        // Lossless retrieval via exact hash and <<ccr:...>> wrapper
        match engine.retrieve(&out.hash) {
            RetrieveOutput::Found {
                original_content, ..
            } => assert_eq!(original_content, original),
            other => panic!("expected Found, got {other:?}"),
        }
        match engine.retrieve(&format!("<<ccr:{}>>", out.hash)) {
            RetrieveOutput::Found {
                original_content, ..
            } => assert_eq!(original_content, original),
            other => panic!("expected Found via marker, got {other:?}"),
        }

        let stats = engine.stats();
        assert_eq!(stats.compressions, 1);
        assert_eq!(stats.retrievals, 2);
        assert_eq!(stats.total_tokens_saved, out.tokens_saved as u64);
    }

    #[test]
    fn compresses_build_logs_preserving_errors() {
        let (_dir, mut engine) = test_engine();
        let mut lines = Vec::new();
        for i in 0..90 {
            lines.push(format!(
                "2026-11-28T10:00:{:02}Z [INFO] Compiling module worker_{i} (cache hit)",
                i % 60
            ));
        }
        lines.push("2026-11-28T10:01:30Z [ERROR] fatal: missing symbol auth_verify_token".into());
        for i in 90..150 {
            lines.push(format!(
                "2026-11-28T10:02:{:02}Z [INFO] Finished auxiliary check step {i}",
                i % 60
            ));
        }
        let original = lines.join("\n");
        let out = engine.compress(&original, ContentHint::Log, "");
        assert!(out.tokens_saved > 0, "expected log savings, got {out:?}");
        assert!(out.compressed.contains("auth_verify_token"));
    }

    #[test]
    fn compresses_grep_search_results() {
        let (_dir, mut engine) = test_engine();
        let mut lines = Vec::new();
        for file_idx in 0..6 {
            for line_idx in 1..20 {
                lines.push(format!(
                    "src/services/module_{file_idx}/handler.ts:{line_idx}:export function handle_{line_idx}() {{ return true; }}"
                ));
            }
        }
        let original = lines.join("\n");
        let out = engine.compress(&original, ContentHint::Auto, "handler");
        assert_eq!(out.content_type, "search");
        assert!(out.tokens_saved > 0, "expected search savings, got {out:?}");
    }

    #[test]
    fn sqlite_store_persists_across_reopen() {
        let dir = tempdir().unwrap();
        let store_path = dir.path().join("ccr.db");
        let stats_path = dir.path().join("stats.jsonl");

        let hash = {
            let mut engine =
                NativeHeadroomEngine::open(&store_path, &stats_path, DEFAULT_TOKENIZER_MODEL)
                    .unwrap();
            engine
                .compress("hello persistent world", ContentHint::Text, "")
                .hash
        };

        let mut reopened =
            NativeHeadroomEngine::open(&store_path, &stats_path, DEFAULT_TOKENIZER_MODEL).unwrap();
        match reopened.retrieve(&hash) {
            RetrieveOutput::Found {
                original_content, ..
            } => assert_eq!(original_content, "hello persistent world"),
            other => panic!("expected persisted payload, got {other:?}"),
        }
    }
}
