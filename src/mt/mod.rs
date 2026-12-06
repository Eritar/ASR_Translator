//! Translation: a `llama-server` sidecar running Hy-MT3, and a scheduler
//! that turns caption events into streamed translations.
//!
//! Scheduling is latest-wins: final captions are translated in order and
//! always pre-empt; in live mode the newest partial caption is translated
//! whenever the translator is idle, and that job is aborted (by closing the
//! HTTP stream, which makes llama-server stop) as soon as a final arrives.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError};

use crate::asr::AsrEvent;
use crate::captions::{Notice, Notify, Shared};
use crate::config::{self, MtModel};

pub mod prompt;
mod reaper;
pub use reaper::install_signal_handler;

/// A running `llama-server`; killed on drop.
pub struct Server {
    child: Child,
    pub base: String,
}

impl Server {
    pub fn start(bin: &Path, model: &Path, gpu: bool, threads: i32, log_path: &Path) -> Result<Server> {
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let log = std::fs::File::create(log_path)?;
        let mut cmd = Command::new(bin);
        cmd.arg("-m")
            .arg(model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["-c", "4096", "-np", "1", "-t", &threads.to_string(), "--no-webui"]);
        if gpu {
            cmd.args(["-ngl", "99"]);
        } else {
            cmd.args(["-ngl", "0", "--device", "none"]);
        }
        if let Some(dir) = bin.parent() {
            cmd.current_dir(dir);
            // Prebuilt Linux archives keep their .so files next to the binary.
            #[cfg(target_os = "linux")]
            cmd.env("LD_LIBRARY_PATH", dir);
        }
        cmd.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        reaper::reap_orphans();
        let child = cmd.spawn().with_context(|| format!("starting {}", bin.display()))?;
        reaper::register(&child);
        let mut s = Server { child, base: format!("http://127.0.0.1:{port}") };
        s.wait_ready(log_path)?;
        Ok(s)
    }

    fn wait_ready(&mut self, log_path: &Path) -> Result<()> {
        let agent = local_agent();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(180) {
            if let Some(status) = self.child.try_wait()? {
                let tail = std::fs::read_to_string(log_path).unwrap_or_default();
                let tail: String = tail.lines().rev().take(8).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
                bail!("llama-server exited ({status}):\n{tail}");
            }
            if let Ok(r) = agent.get(&format!("{}/health", self.base)).call() {
                if r.status() == 200 {
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        bail!("llama-server did not become ready (see {})", log_path.display())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        reaper::unregister(self.child.id());
    }
}

fn local_agent() -> ureq::Agent {
    ureq::Agent::config_builder().proxy(None).timeout_connect(Some(Duration::from_secs(5))).build().into()
}

pub struct Outcome {
    pub text: String,
    pub aborted: bool,
    pub first_ms: u32,
    pub total_ms: u32,
}

/// Stream a completion; `on_text` sees the accumulated text after every
/// token and returns false to abort.
fn complete(agent: &ureq::Agent, base: &str, prompt: &str, n_predict: u32, mut on_text: impl FnMut(&str) -> bool) -> Result<Outcome> {
    let t0 = Instant::now();
    let body = serde_json::json!({
        "prompt": prompt,
        "n_predict": n_predict,
        "stream": true,
        // Greedy: sampling would reword nearly identical updates (flicker).
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "cache_prompt": true,
        "stop": ["\n\n"],
    });
    let resp = agent.post(&format!("{base}/completion")).send_json(&body)?;
    let reader = BufReader::new(resp.into_body().into_reader());
    let mut text = String::new();
    let mut first_ms = 0u32;
    for line in reader.lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data: ") else { continue };
        let v: serde_json::Value = serde_json::from_str(data)?;
        if let Some(c) = v["content"].as_str() {
            if !c.is_empty() {
                if first_ms == 0 {
                    first_ms = t0.elapsed().as_millis() as u32;
                }
                text.push_str(c);
                if !on_text(text.trim()) {
                    // Dropping the reader closes the connection; the server
                    // notices and stops generating.
                    return Ok(Outcome { text: text.trim().into(), aborted: true, first_ms, total_ms: t0.elapsed().as_millis() as u32 });
                }
            }
        }
        if v["stop"].as_bool() == Some(true) {
            break;
        }
    }
    Ok(Outcome { text: text.trim().into(), aborted: false, first_ms, total_ms: t0.elapsed().as_millis() as u32 })
}

#[derive(Clone, Debug)]
pub struct MtConfig {
    pub model_kind: MtModel,
    pub target_lang: String,
    pub live_partials: bool,
    pub use_context: bool,
}

pub fn spawn(cfg: MtConfig, server: Server, events: Receiver<AsrEvent>, caps: Shared, notify: Notify, stop: Arc<AtomicBool>) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("mt".into())
        .spawn(move || {
            let (caps2, notify2) = (caps.clone(), notify.clone());
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let mut s = Scheduler::new(cfg, server, caps, notify, stop.clone());
                s.run(&events, &stop);
            }));
            if r.is_err() {
                let msg = format!("translator crashed (details in {})", crate::log_path().display());
                caps2.lock().error = Some(msg.clone());
                notify2(Notice::Error(msg));
            }
        })
        .expect("spawn mt thread")
}

/// Put an ASR event on screen (and tell observers) right away, even while a
/// translation is streaming.
fn display(caps: &Shared, notify: &Notify, e: &AsrEvent) {
    match e {
        AsrEvent::Partial { id, text, audio_ms } | AsrEvent::Final { id, text, audio_ms } => {
            let is_final = matches!(e, AsrEvent::Final { .. });
            caps.lock().set_source(*id, text, is_final);
            notify(Notice::Source { id: *id, text: text.clone(), is_final, audio_ms: *audio_ms });
        }
        AsrEvent::Status(s) => {
            caps.lock().status = s.clone();
            notify(Notice::Status(s.clone()));
        }
        AsrEvent::Error(s) => {
            caps.lock().error = Some(s.clone());
            notify(Notice::Error(s.clone()));
        }
    }
}

struct Pending {
    id: u64,
    text: String,
    changed_at: Instant,
}

struct Scheduler {
    cfg: MtConfig,
    server: Server,
    agent: ureq::Agent,
    caps: Shared,
    notify: Notify,
    finals: VecDeque<(u64, String)>,
    partial: Option<Pending>,
    /// Source text of the last partial we translated (skip if unchanged).
    last_partial_src: String,
    /// Recent final source captions, for context.
    history: VecDeque<String>,
    /// Latest translation per caption (StreamRevise "previous translation").
    last_tr: Option<(u64, String)>,
    stop: Arc<AtomicBool>,
}

impl Scheduler {
    fn new(cfg: MtConfig, server: Server, caps: Shared, notify: Notify, stop: Arc<AtomicBool>) -> Scheduler {
        Scheduler {
            cfg,
            server,
            agent: local_agent(),
            caps,
            notify,
            finals: VecDeque::new(),
            partial: None,
            last_partial_src: String::new(),
            history: VecDeque::new(),
            last_tr: None,
            stop,
        }
    }

    /// Apply one ASR event: show it, then queue it for translation.
    fn handle(&mut self, e: AsrEvent) {
        display(&self.caps, &self.notify, &e);
        self.schedule(e);
    }

    /// Queue an (already displayed) event for translation.
    fn schedule(&mut self, e: AsrEvent) {
        match e {
            AsrEvent::Partial { id, text, .. } => {
                self.partial = Some(Pending { id, text, changed_at: Instant::now() });
            }
            AsrEvent::Final { id, text, .. } => {
                if self.partial.as_ref().is_some_and(|p| p.id <= id) {
                    self.partial = None;
                }
                self.finals.push_back((id, text));
            }
            AsrEvent::Status(_) | AsrEvent::Error(_) => {}
        }
    }

    /// Is the pending partial worth translating now?
    fn partial_ready(&self) -> bool {
        let Some(p) = &self.partial else { return false };
        if !self.cfg.live_partials || p.text == self.last_partial_src {
            return false;
        }
        let grown = p.text.chars().count().abs_diff(self.last_partial_src.chars().count());
        grown >= 6 || p.changed_at.elapsed() >= Duration::from_millis(250)
    }

    fn run(&mut self, events: &Receiver<AsrEvent>, stop: &AtomicBool) {
        loop {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            if self.finals.is_empty() && !self.partial_ready() {
                match events.recv_timeout(Duration::from_millis(50)) {
                    Ok(e) => {
                        self.handle(e);
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        // Source finished: drain remaining finals, then exit.
                        if self.finals.is_empty() {
                            return;
                        }
                    }
                }
            }
            while let Ok(e) = events.try_recv() {
                self.handle(e);
            }
            if let Some((id, text)) = self.finals.pop_front() {
                self.translate(id, &text, true, events);
                self.push_history(text);
            } else if self.partial_ready() {
                let p = self.partial.as_ref().unwrap();
                let (id, text) = (p.id, p.text.clone());
                self.last_partial_src = text.clone();
                self.translate(id, &text, false, events);
            }
        }
    }

    fn build_prompt(&self, id: u64, src: &str, is_final: bool) -> String {
        let (_, en, zh) = config::target_lang(&self.cfg.target_lang);
        let ctx: Vec<String> = if self.cfg.use_context { self.history.iter().cloned().collect() } else { vec![] };
        match self.cfg.model_kind {
            MtModel::StreamRevise => {
                let prev = self.last_tr.as_ref().filter(|(i, _)| *i == id).map(|(_, t)| t.as_str());
                prompt::stream_revise(zh, &ctx, prev, is_final, src)
            }
            _ => prompt::with_context(en, zh, &ctx, src),
        }
    }

    fn translate(&mut self, id: u64, src: &str, is_final: bool, events: &Receiver<AsrEvent>) {
        let prompt = self.build_prompt(id, src, is_final);
        let n_predict = (src.chars().count() as u32 * 2 + 32).min(512);
        let (caps, notify) = (self.caps.clone(), self.notify.clone());
        // A partial job whose text turns out to be the whole final caption
        // is promoted instead of aborted and restarted (the prompt would be
        // the same), saving a full translation round on most sentences.
        // StreamRevise prompts differ between partial and final, so no.
        let promotable = !is_final && self.cfg.model_kind != MtModel::StreamRevise;
        let mut promoted = false;
        let mut other_final = false;
        let mut queued = Vec::new();
        let agent = self.agent.clone();
        let base = self.server.base.clone();
        let stop = self.stop.clone();
        let res = complete(&agent, &base, &prompt, n_predict, |t| {
            // Keep the source text live while translating.
            while let Ok(e) = events.try_recv() {
                display(&caps, &notify, &e);
                if let AsrEvent::Final { id: fid, text, .. } = &e {
                    if promotable && *fid == id && same_text(text, src) {
                        promoted = true;
                    } else {
                        other_final = true;
                    }
                }
                queued.push(e);
            }
            let is_final = is_final || promoted;
            caps.lock().set_translation(id, t, false, is_final);
            // A partial job yields to any new final caption.
            !stop.load(Ordering::Relaxed) && (is_final || !other_final)
        });
        let aborted = res.as_ref().map_or(true, |o| o.aborted);
        for e in queued {
            if promoted && !aborted && matches!(&e, AsrEvent::Final { id: fid, .. } if *fid == id) {
                if let AsrEvent::Final { text, .. } = e {
                    self.push_history(text);
                }
                continue; // already translated
            }
            self.schedule(e);
        }
        let is_final = is_final || promoted;
        match res {
            Ok(o) => {
                if !o.aborted {
                    self.caps.lock().set_translation(id, &o.text, true, is_final);
                    self.last_tr = Some((id, o.text.clone()));
                    if is_final {
                        self.caps.lock().mt_ms = Some(o.total_ms);
                    }
                } else {
                    self.caps.lock().set_translation(id, &o.text, true, false);
                }
                (self.notify)(Notice::Translation { id, text: o.text, is_final, aborted: o.aborted, first_ms: o.first_ms, total_ms: o.total_ms });
            }
            Err(e) => {
                let msg = format!("translation failed: {e:#}");
                log::error!("{msg}");
                self.caps.lock().error = Some(msg.clone());
                (self.notify)(Notice::Error(msg));
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }

    fn push_history(&mut self, text: String) {
        self.history.push_back(text);
        while self.history.len() > 2 {
            self.history.pop_front();
        }
    }
}

/// Equal up to surrounding whitespace and trailing punctuation.
fn same_text(a: &str, b: &str) -> bool {
    let t = |s: &str| s.trim().trim_end_matches(|c: char| c.is_ascii_punctuation() || "。！？…、，".contains(c)).trim_end().to_string();
    t(a) == t(b)
}

/// Start llama-server, falling back to the CPU-only build if the preferred
/// (GPU-capable) build fails to launch on this machine.
pub fn start_server(model: &Path, gpu: bool, threads: i32, progress: &crate::models::Progress) -> Result<Server> {
    let log = crate::models::cache_dir().join("llama-server.log");
    let mut last_err = anyhow!("no llama-server");
    for variant in 0..2 {
        let bin = crate::models::ensure_llama_server(variant, progress)?;
        progress("starting translator", 0, 0);
        match Server::start(&bin, model, gpu, threads, &log) {
            Ok(s) => return Ok(s),
            Err(e) => {
                log::warn!("llama-server variant {variant} failed: {e:#}");
                last_err = e;
            }
        }
    }
    Err(last_err)
}
