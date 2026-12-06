//! LiveCaption: live captions and translation for an app's (or the whole
//! system's) audio, fully local. See README.md.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod asr;
mod audio;
mod captions;
mod config;
mod models;
mod mt;
mod pipeline;
mod ui;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, ValueEnum};

use captions::{Captions, Notice};
use config::{AsrEngine, MtModel, Settings, SourceSel};
use pipeline::{Input, Pipeline};

#[derive(Clone, Copy, ValueEnum)]
enum AsrArg {
    Nemotron,
    Parakeet,
    Qwen3,
}

#[derive(Clone, Copy, ValueEnum)]
enum MtArg {
    Q4,
    Q8,
    Revise,
}

#[derive(Parser)]
#[command(version, about = "Live captions + translation for any app's audio, running locally")]
struct Args {
    /// Print captions to the terminal instead of showing the overlay.
    #[arg(long)]
    headless: bool,
    /// Use a WAV file as input instead of capturing audio (testing).
    #[arg(long)]
    wav: Option<PathBuf>,
    /// With --wav: feed the file as fast as possible instead of real time.
    #[arg(long)]
    fast: bool,
    /// Capture this app (name as shown by --list-sources). Default: saved
    /// choice, or the whole system.
    #[arg(long)]
    app: Option<String>,
    /// Capture the whole system output.
    #[arg(long)]
    system: bool,
    /// List capturable sources and exit.
    #[arg(long)]
    list_sources: bool,
    /// Source language locale for Nemotron (e.g. en-US, de-DE) or "auto".
    #[arg(long)]
    src: Option<String>,
    /// Target language code (e.g. en, de, zh, ja).
    #[arg(long)]
    tgt: Option<String>,
    #[arg(long, value_enum)]
    asr: Option<AsrArg>,
    #[arg(long, value_enum)]
    mt: Option<MtArg>,
    /// Offload to the GPU where available.
    #[arg(long)]
    gpu: bool,
    /// Only translate finished captions.
    #[arg(long)]
    no_partials: bool,
    /// Don't give the translator previous captions as context.
    #[arg(long)]
    no_context: bool,
    /// Nemotron lookahead frames: 0, 3, 6 or 13 (0/240/480/1040 ms).
    #[arg(long)]
    att_right: Option<i32>,
    /// Silence (ms) that ends an utterance.
    #[arg(long)]
    pause_ms: Option<u32>,
    /// Longest caption in characters before it is cut (default 100).
    #[arg(long)]
    max_chars: Option<usize>,
    /// Only cut at sentence ends, not at commas.
    #[arg(long)]
    no_clause_split: bool,
    #[arg(long)]
    asr_threads: Option<i32>,
    #[arg(long)]
    mt_threads: Option<i32>,
}

fn apply_args(s: &mut Settings, a: &Args) {
    if let Some(v) = &a.src {
        s.asr_language = v.clone();
    }
    if let Some(v) = &a.tgt {
        s.target_lang = v.clone();
    }
    if let Some(v) = a.asr {
        s.asr_engine = match v {
            AsrArg::Nemotron => AsrEngine::Nemotron,
            AsrArg::Parakeet => AsrEngine::Parakeet,
            AsrArg::Qwen3 => AsrEngine::Qwen3,
        };
    }
    if let Some(v) = a.mt {
        s.mt_model = match v {
            MtArg::Q4 => MtModel::HyMt3Q4,
            MtArg::Q8 => MtModel::HyMt3Q8,
            MtArg::Revise => MtModel::StreamRevise,
        };
    }
    if a.gpu {
        s.use_gpu = true;
    }
    if a.no_partials {
        s.live_partials = false;
    }
    if a.no_context {
        s.use_context = false;
    }
    if let Some(v) = a.att_right {
        s.att_right = v;
    }
    if let Some(v) = a.pause_ms {
        s.pause_ms = v;
    }
    if let Some(v) = a.max_chars {
        s.max_caption_chars = v;
    }
    if a.no_clause_split {
        s.split_clauses = false;
    }
    if let Some(v) = a.asr_threads {
        s.asr_threads = v;
    }
    if let Some(v) = a.mt_threads {
        s.mt_threads = v;
    }
    if a.system {
        s.source = SourceSel::default();
    }
    if let Some(app) = &a.app {
        let found = audio::list_sources().into_iter().find(|x| x.id.is_some() && (x.name == *app || x.name.contains(app.as_str())));
        s.source = match found {
            Some(x) => SourceSel { id: x.id, name: Some(x.name) },
            None => SourceSel { id: None, name: Some(app.clone()) },
        };
    }
}

/// This run's log file (the previous run's is kept as `livecaption.prev.log`).
pub fn log_path() -> std::path::PathBuf {
    models::cache_dir().join("livecaption.log")
}

/// Log to stderr and to the log file: when started from Finder / Explorer
/// there is no terminal, and the file is the only trace of what happened.
struct Tee(Option<std::fs::File>);

impl std::io::Write for Tee {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let _ = std::io::stderr().write_all(buf);
        if let Some(f) = &mut self.0 {
            let _ = f.write_all(buf);
            let _ = f.flush();
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn init_logging() {
    let path = log_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::rename(&path, path.with_file_name("livecaption.prev.log"));
    let file = std::fs::File::create(&path).ok();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .target(env_logger::Target::Pipe(Box::new(Tee(file))))
        .init();
    log::info!("livecaption {} on {} {}", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH);
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        log::error!(
            "PANIC in thread '{}': {info}\n{}",
            thread.name().unwrap_or("?"),
            std::backtrace::Backtrace::force_capture()
        );
        default_hook(info);
    }));
}

fn main() {
    init_logging();
    let args = Args::parse();
    mt::install_signal_handler();
    if args.list_sources {
        for s in audio::list_sources() {
            println!("{:<12} {}", s.id.as_deref().unwrap_or("system"), s.name);
        }
        return;
    }
    let mut settings = Settings::load();
    apply_args(&mut settings, &args);
    if args.headless {
        headless(settings, &args);
    } else if let Err(e) = ui::run(settings, args.wav.clone()) {
        log::error!("ui: {e:#}");
        std::process::exit(1);
    }
    log::info!("exiting normally");
}

fn headless(settings: Settings, args: &Args) {
    // Times are relative to when audio starts flowing (after model loading),
    // so for --wav input "wall - audio" is the caption lag.
    let t0 = parking_lot::Mutex::new(Instant::now());
    let caps = Captions::new(settings.history);
    let print = move |n: Notice| {
        if matches!(&n, Notice::Status(s) if s == pipeline::LISTENING) {
            *t0.lock() = Instant::now();
        }
        let t = t0.lock().elapsed().as_secs_f64();
        match n {
            Notice::Source { id, text, is_final, audio_ms } => {
                let tag = if is_final { "ASR  FINAL" } else { "asr  part " };
                println!("{t:7.2}s [audio {:6.2}s] {tag} #{id}: {text}", audio_ms as f64 / 1000.0);
            }
            Notice::Translation { id, text, is_final, aborted, first_ms, total_ms } => {
                let tag = match (is_final, aborted) {
                    (true, _) => "MT   FINAL",
                    (false, true) => "mt   abort",
                    (false, false) => "mt   part ",
                };
                println!("{t:7.2}s {tag} #{id} ({first_ms}/{total_ms} ms): {text}");
            }
            Notice::Status(s) => println!("{t:7.2}s status: {s}"),
            Notice::Error(s) => println!("{t:7.2}s ERROR: {s}"),
        }
    };
    let notify: captions::Notify = Arc::new(print);
    let (done_tx, done_rx) = crossbeam_channel::bounded(1);
    let input = match &args.wav {
        Some(p) => Input::Wav { path: p.clone(), realtime: !args.fast, done: done_tx },
        None => Input::Capture(settings.source.clone()),
    };
    let p = Pipeline::start(settings, input, caps, notify);
    if args.wav.is_some() {
        let _ = done_rx.recv();
        p.finish_input();
        p.join();
    } else {
        // Run until Ctrl+C.
        loop {
            std::thread::park();
        }
    }
}
