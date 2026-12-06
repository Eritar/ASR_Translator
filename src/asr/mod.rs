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
    pub split: SplitPolicy,
}

pub fn spawn(cfg: AsrConfig, audio: Receiver<Vec<f32>>, ev: Sender<AsrEvent>, stop: Arc<AtomicBool>) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("asr".into())
        .spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&cfg, &audio, &ev, &stop)));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    log::error!("asr: {e:#}");
                    let _ = ev.send(AsrEvent::Error(format!("speech engine: {e:#}")));
                }
                Err(_) => {
                    let _ = ev.send(AsrEvent::Error(format!("speech engine crashed (details in {})", crate::log_path().display())));
                }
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

/// How captions are cut inside continuous speech (a pause always ends one).
#[derive(Clone, Copy, Debug)]
pub struct SplitPolicy {
    /// Longest caption, in characters, for Latin-like text (CJK gets 40%).
    pub max_chars: usize,
    /// Also cut long sentences at commas / semicolons / colons.
    pub clauses: bool,
}

impl Default for SplitPolicy {
    fn default() -> Self {
        SplitPolicy { max_chars: 100, clauses: true }
    }
}

impl SplitPolicy {
    fn limit(&self, s: &str) -> usize {
        if is_cjk_text(s) { (self.max_chars * 2 / 5).max(12) } else { self.max_chars.max(20) }
    }

    /// Byte index where caption text `s` should be cut, if anywhere:
    /// a sentence end; else (optionally) a clause end once the caption is
    /// reasonably long; else a forced cut when it exceeds the limit.
    pub fn split_point(&self, s: &str) -> Option<usize> {
        if let Some(i) = sentence_end(s) {
            return Some(i);
        }
        let lim = self.limit(s);
        if self.clauses {
            if let Some(i) = clause_end(s, lim * 2 / 5) {
                return Some(i);
            }
        }
        (s.chars().count() > lim).then(|| soft_split(s, lim))
    }
}

fn is_cjk_text(s: &str) -> bool {
    s.chars().filter(|&c| is_cjk(c)).count() * 2 > s.chars().count()
}

/// Byte index just past the first clause punctuation that has at least
/// `min_chars` before it and more speech after it.
fn clause_end(s: &str, min_chars: usize) -> Option<usize> {
    let mut it = s.char_indices().peekable();
    let mut count = 0;
    while let Some((i, c)) = it.next() {
        count += 1;
        let end = i + c.len_utf8();
        let next = it.peek().map(|&(_, n)| n);
        let hit = match c {
            '，' | '、' | '；' | '：' => next.is_some(),
            ',' | ';' | ':' => next.is_some_and(char::is_whitespace) && s[end..].trim_start().chars().next().is_some(),
            '—' | '–' => next.is_some(),
            _ => false,
        };
        if hit && count >= min_chars {
            return Some(end);
        }
    }
    None
}

/// Number of letters/digits in `s`: the unit used to match the same text
/// across re-decodes, ignoring punctuation and spacing differences.
pub(crate) fn alnum_count(s: &str) -> usize {
    s.chars().filter(|c| c.is_alphanumeric()).count()
}

/// `text` without its first `n` letters/digits (and the punctuation and
/// spaces that follow them).
pub(crate) fn skip_alnum(text: &str, n: usize) -> &str {
    let mut seen = 0;
    let mut start = 0;
    if n > 0 {
        let mut found = false;
        for (i, c) in text.char_indices() {
            if c.is_alphanumeric() {
                seen += 1;
                if seen == n {
                    start = i + c.len_utf8();
                    found = true;
                    break;
                }
            }
        }
        if !found {
            return "";
        }
    }
    text[start..].trim_start_matches(|c: char| c.is_whitespace() || ",.;:!?。，、！？；：…".contains(c))
}

/// Where to force-split an overlong caption: after the last comma-ish
/// punctuation or space before the limit.
pub(crate) fn soft_split(s: &str, limit: usize) -> usize {
    let cut = s.char_indices().nth(limit).map_or(s.len(), |(i, _)| i);
    let head = &s[..cut];
    for pats in [&[", ", "，", "、", "; ", "；", "：", ": "][..], &[" "][..]] {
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
    fn splits_long_sentences_at_clauses() {
        let p = SplitPolicy { max_chars: 100, clauses: true };
        let s = "Of course, it was impossible to connect the dots looking forward when I was in college, but it";
        assert_eq!(&s[..p.split_point(s).unwrap()], "Of course, it was impossible to connect the dots looking forward when I was in college,");
        // Too short before the comma: wait.
        assert_eq!(p.split_point("Of course, it was"), None);
        // Numbers aren't clauses.
        assert_eq!(p.split_point("we counted 1,000,000 of them and then some more of them"), None);
        let off = SplitPolicy { clauses: false, ..p };
        assert_eq!(off.split_point(s), None);
        assert_eq!(p.split_point("这是一个很长的句子，我们需要在这里把它分开，然后继续"), Some("这是一个很长的句子，我们需要在这里把它分开，".len()));
    }

    #[test]
    fn skips_committed_text() {
        assert_eq!(skip_alnum("Hello there, world. Next one", 15), "Next one");
        assert_eq!(skip_alnum("Hello", 0), "Hello");
        assert_eq!(skip_alnum("Hi", 5), "");
        assert_eq!(alnum_count("Hello there, world."), 15);
    }

    #[test]
    fn soft_split_prefers_commas() {
        let s = "one two three, four five six seven eight";
        assert_eq!(&s[..soft_split(s, 30)], "one two three, ");
    }
}
