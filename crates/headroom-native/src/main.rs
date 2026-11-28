//! Native Rust Headroom CLI & stdio MCP server.
//!
//! Self-contained single binary (zero Python, zero Docker, zero ONNX Runtime, zero open TCP ports).

mod engine;
mod mcp;

use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use crate::engine::{
    default_stats_path, default_store_path, ContentHint, NativeHeadroomEngine, RetrieveOutput,
    DEFAULT_TOKENIZER_MODEL,
};

#[derive(Parser, Debug)]
#[command(
    name = "headroom",
    version = env!("CARGO_PKG_VERSION"),
    about = "Native Rust Headroom context compression CLI and stdio MCP server"
)]
struct Cli {
    /// Path to the local SQLite CCR store (defaults to ~/.headroom/ccr.db).
    #[arg(long, global = true, env = "HEADROOM_CCR_DB")]
    store: Option<PathBuf>,

    /// Path to the session stats JSONL file (defaults to ~/.headroom/session_stats.jsonl).
    #[arg(long, global = true, env = "HEADROOM_STATS_FILE")]
    stats_file: Option<PathBuf>,

    /// Tokenizer model name used for reporting token counts.
    #[arg(long, global = true, default_value = DEFAULT_TOKENIZER_MODEL)]
    model: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Print native Headroom version and engine mode.
    Version,

    /// Compress text from stdin or --file and store the lossless original in SQLite CCR.
    Compress {
        /// Read input from a file instead of stdin.
        #[arg(short, long)]
        file: Option<PathBuf>,

        /// Content type hint: auto, json, diff, log, search, text.
        #[arg(long = "content-type", default_value = "auto")]
        content_type: String,

        /// Optional relevance query to preserve matching sections.
        #[arg(short, long, default_value = "")]
        query: String,

        /// Output format: text or json.
        #[arg(long, default_value = "json")]
        format: String,
    },

    /// Retrieve original uncompressed content by hash from the local SQLite CCR store.
    Retrieve {
        /// CCR hash key (bare 24-char hex or <<ccr:HASH>> marker).
        hash: String,

        /// Output format: text or json.
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Show local compression and token-savings statistics.
    Stats {
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Model Context Protocol (MCP) server commands.
    Mcp {
        #[command(subcommand)]
        action: McpCommands,
    },
}

#[derive(Subcommand, Debug)]
enum McpCommands {
    /// Run the stdio JSON-RPC MCP server exposing headroom_compress, headroom_retrieve, headroom_stats.
    Serve,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if matches!(cli.command, Commands::Version) {
        println!("headroom {} (native-rust)", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let store_path = cli.store.unwrap_or_else(default_store_path);
    let stats_path = cli.stats_file.unwrap_or_else(default_stats_path);
    let mut engine = NativeHeadroomEngine::open(&store_path, &stats_path, &cli.model)?;

    match cli.command {
        Commands::Version => unreachable!(),
        Commands::Compress {
            file,
            content_type,
            query,
            format,
        } => {
            let Some(hint) = ContentHint::parse(&content_type) else {
                bail!(
                    "Unsupported --content-type '{content_type}'. Use one of: auto, json, diff, log, search, text"
                );
            };
            let input = match file {
                Some(path) => fs::read_to_string(&path)
                    .with_context(|| format!("failed to read {}", path.display()))?,
                None => {
                    let mut buf = String::new();
                    io::stdin()
                        .read_to_string(&mut buf)
                        .context("failed to read stdin")?;
                    buf
                }
            };
            let result = engine.compress(&input, hint, &query);
            match format.trim().to_ascii_lowercase().as_str() {
                "text" => {
                    println!("{}", result.compressed);
                }
                "json" => {
                    println!("{}", serde_json::to_string(&result)?);
                }
                other => bail!("Unsupported --format '{other}'. Use 'json' or 'text'."),
            }
        }
        Commands::Retrieve { hash, format } => {
            let result = engine.retrieve(&hash);
            match format.trim().to_ascii_lowercase().as_str() {
                "json" => {
                    println!("{}", serde_json::to_string(&result)?);
                    if matches!(result, RetrieveOutput::Missing { .. }) {
                        std::process::exit(1);
                    }
                }
                "text" => match result {
                    RetrieveOutput::Found {
                        original_content, ..
                    } => {
                        print!("{original_content}");
                    }
                    RetrieveOutput::Missing { error, .. } => {
                        eprintln!("headroom retrieve: {error}");
                        std::process::exit(1);
                    }
                },
                other => bail!("Unsupported --format '{other}'. Use 'text' or 'json'."),
            }
        }
        Commands::Stats { json: as_json } => {
            let stats = engine.stats();
            if as_json {
                println!("{}", serde_json::to_string(&stats)?);
            } else {
                println!("Headroom Native Session Summary (v{})", stats.version);
                println!("========================================");
                println!("Mode:               {}", stats.mode);
                println!("Compressions:       {}", stats.compressions);
                println!("Retrievals:         {}", stats.retrievals);
                println!("Tokens saved:       {} ({}%)", stats.total_tokens_saved, stats.savings_percent);
                println!("Est. cost saved:    ${:.4}", stats.estimated_cost_saved_usd);
                println!("CCR store entries:  {} ({})", stats.store_entries, stats.store_path);
            }
        }
        Commands::Mcp {
            action: McpCommands::Serve,
        } => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            mcp::serve_stdio(&mut engine, stdin.lock(), stdout.lock())?;
        }
    }

    Ok(())
}
