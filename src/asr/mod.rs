//! Speech recognition thread: VAD-gated streaming (Nemotron) or VAD-segmented
//! re-decoding (Parakeet v3 / Qwen3-ASR), emitting partial and final
//! captions.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::Result;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};

use crate::config::AsrEngine;

#[cfg(feature = "engine")]
mod offline;
#[cfg(feature = "engine")]
mod streaming;
#[cfg(feature = "engine")]
mod vad;

#[derive(Clone, Debug)]
pub enum AsrEvent {
    /// In-progress caption `id` (replaces the previous partial of `id`).
    Partial { id: u64, text: String, audio_ms: u64 },
    /// Caption `id` is final. The next caption gets `id + 1`.
    Final { id: u64, text: String, audio_ms: u64 },
    Status(String),
    Error(String),
}

#[derive(Clone, Debug)]
pub struct AsrConfig {
    pub engine: AsrEngine,
    pub model: PathBuf,
    pub vad: PathBuf,
    /// Nemotron locale or "auto".
    pub language: String,
    pub att_right: i32,
    pub threads: i32,
    pub gpu: bool,
    pub pause_ms: u32,
}

pub fn spawn(cfg: AsrConfig, audio: Receiver<Vec<f32>>, ev: Sender<AsrEvent>, stop: Arc<AtomicBool>) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("asr".into())
        .spawn(move || {
            if let Err(e) = run(&cfg, &audio, &ev, &stop) {
                log::error!("asr: {e:#}");
                let _ = ev.send(AsrEvent::Error(format!("speech engine: {e:#}")));
            }
        })
        .expect("spawn asr thread")
}

#[cfg(feature = "engine")]
fn run(cfg: &AsrConfig, audio: &Receiver<Vec<f32>>, ev: &Sender<AsrEvent>, stop: &AtomicBool) -> Result<()> {
    use transcribe_cpp::{Backend, Model, ModelOptions, SessionOptions};

    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Err(e) = transcribe_cpp::init_backends_default() {
            log::warn!("loading compute backends: {e}");
        }
    });
    let _ = ev.send(AsrEvent::Status("loading speech model…".into()));
    let backend = if cfg.gpu { Backend::Auto } else { Backend::Cpu };
    let model = Model::load_with(&cfg.model, &ModelOptions { backend, ..Default::default() })?;
    let mut session = model.session_with(&SessionOptions { n_threads: cfg.threads, ..Default::default() })?;
    let mut vad = vad::Vad::new(&cfg.vad)?;
    let _ = ev.send(AsrEvent::Status(format!("{} on {}", cfg.engine.short_name(), model.backend())));
    log::info!("asr: {} ({}) on {}, {} threads", model.arch(), model.variant(), model.backend(), cfg.threads);
    let src = Batcher { rx: audio, stop, pending: Default::default() };
    if cfg.engine.is_streaming() {
        streaming::run(&mut session, &mut vad, cfg, &src, ev)
    } else {
        offline::run(&mut session, &mut vad, cfg, &src, ev)
    }
}

#[cfg(not(feature = "engine"))]
fn run(_: &AsrConfig, _: &Receiver<Vec<f32>>, _: &Sender<AsrEvent>, _: &AtomicBool) -> Result<()> {
    anyhow::bail!("built without the speech engine")
}

/// Largest slice handed to the engines (160 ms). Bigger backlogs (catch-up
/// after a slow decode, or fast file input) are split so VAD decisions such
/// as onset and pause stay aligned with the audio they describe.
const MAX_SLICE: usize = 2_560;

/// Pulls audio off the channel: whatever is queued, in slices of at most
/// `MAX_SLICE` samples.
pub(crate) struct Batcher<'a> {
    rx: &'a Receiver<Vec<f32>>,
    stop: &'a AtomicBool,
    pending: std::cell::RefCell<std::collections::VecDeque<f32>>,
}

impl Batcher<'_> {
    /// Audio received but not yet handed out, in samples.
    pub fn backlog(&self) -> usize {
        self.pending.borrow().len() + self.rx.len() * 320
    }

    /// `None` = stop requested, or source closed and drained.
    pub fn next(&self) -> Option<Vec<f32>> {
        let mut pending = self.pending.borrow_mut();
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            while let Ok(more) = self.rx.try_recv() {
                pending.extend(more);
            }
            if !pending.is_empty() {
                let n = pending.len().min(MAX_SLICE);
                return Some(pending.drain(..n).collect());
            }
            match self.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(v) => pending.extend(v),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF)
}

/// Remove spaces the tokenizer sometimes puts between CJK characters
/// ("自 一 九 八 八 年" → "自一九八八年"); spaces next to Latin text stay.
pub(crate) fn clean_text(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == ' ' && i > 0 && i + 1 < chars.len() {
            let (a, b) = (chars[i - 1], chars[i + 1]);
            let cjkish = |c: char| is_cjk(c) || "，。！？、：；".contains(c);
            if cjkish(a) && cjkish(b) {
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Byte index just past the first sentence end in `s`, if any. ASCII
/// punctuation must be followed by whitespace (so "3.5" or a not-yet-arrived
/// next word don't split); CJK full-width punctuation splits immediately.
pub(crate) fn sentence_end(s: &str) -> Option<usize> {
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let end = i + c.len_utf8();
        match c {
            '。' | '！' | '？' | '…' => return Some(end),
            '.' | '!' | '?' => {
                if let Some(&(_, n)) = it.peek() {
                    if n.is_whitespace() && s[..i].trim().chars().count() >= 6 {
                        return Some(end);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Caption length limit before a forced split (CJK text is denser).
pub(crate) fn max_chars(s: &str) -> usize {
    if s.chars().filter(|&c| is_cjk(c)).count() * 2 > s.chars().count() { 48 } else { 140 }
}

/// Where to force-split an overlong caption: after the last comma-ish
/// punctuation or space before the limit.
pub(crate) fn soft_split(s: &str, limit: usize) -> usize {
    let cut = s.char_indices().nth(limit).map_or(s.len(), |(i, _)| i);
    let head = &s[..cut];
    for pats in [&[", ", "，", "、", "; ", "：", ": "][..], &[" "][..]] {
        if let Some((i, p)) = pats.iter().filter_map(|p| head.rfind(p).map(|i| (i, *p))).max_by_key(|(i, _)| *i) {
            if i > cut / 3 {
                return i + p.len();
            }
        }
    }
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences() {
        assert_eq!(sentence_end("Hello there. How are"), Some(12));
        assert_eq!(sentence_end("Version 3.5 is out"), None);
        assert_eq!(sentence_end("It is done."), None); // wait for next word / pause
        assert_eq!(sentence_end("Hi. You"), None); // too short
        assert_eq!(sentence_end("你好。今天"), Some("你好。".len()));
    }

    #[test]
    fn cleans_cjk_spaces() {
        assert_eq!(clean_text("自 一 九 八 八 年 以 来 OK 的。 这样"), "自一九八八年以来 OK 的。这样");
        assert_eq!(clean_text("hello world"), "hello world");
    }

    #[test]
    fn soft_split_prefers_commas() {
        let s = "one two three, four five six seven eight";
        assert_eq!(&s[..soft_split(s, 30)], "one two three, ");
    }
}
