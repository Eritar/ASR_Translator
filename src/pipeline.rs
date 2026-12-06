//! Wires capture → ASR → translation for one configuration. Startup
//! (downloads, model loads) runs on a background thread; dropping the
//! pipeline stops everything.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use anyhow::Result;
use parking_lot::Mutex;

use crate::asr::{self, AsrConfig};
use crate::audio::{self, Capture};
use crate::captions::{Notice, Notify, Shared};
use crate::config::{AsrEngine, Settings, SourceSel};
use crate::models::{self, Progress};
use crate::mt::{self, MtConfig};

/// Status sent once audio starts flowing (headless resets its clock here).
pub const LISTENING: &str = "listening";

pub enum Input {
    Capture(SourceSel),
    /// Test input: a WAV file played at real-time pace (or as fast as
    /// possible); `done` fires when the file (plus trailing silence) is sent.
    Wav { path: PathBuf, realtime: bool, done: crossbeam_channel::Sender<()> },
}

#[derive(Default)]
struct Parts {
    capture: Option<Capture>,
    asr: Option<JoinHandle<()>>,
    mt: Option<JoinHandle<()>>,
}

pub struct Pipeline {
    stop: Arc<AtomicBool>,
    parts: Arc<Mutex<Parts>>,
    startup: Option<JoinHandle<()>>,
}

impl Pipeline {
    pub fn start(settings: Settings, input: Input, caps: Shared, notify: Notify) -> Pipeline {
        let stop = Arc::new(AtomicBool::new(false));
        let parts = Arc::new(Mutex::new(Parts::default()));
        let (s, p) = (stop.clone(), parts.clone());
        let startup = std::thread::Builder::new()
            .name("startup".into())
            .spawn(move || {
                if let Err(e) = startup(&settings, input, &caps, &notify, &s, &p) {
                    let msg = format!("{e:#}");
                    log::error!("startup: {msg}");
                    let mut c = caps.lock();
                    c.progress = None;
                    c.error = Some(msg.clone());
                    drop(c);
                    notify(Notice::Error(msg));
                }
            })
            .expect("spawn startup thread");
        Pipeline { stop, parts, startup: Some(startup) }
    }

    /// Wait until the pipeline has drained (input finished, all captions
    /// translated). Used by headless mode.
    pub fn join(mut self) {
        if let Some(h) = self.startup.take() {
            let _ = h.join();
        }
        let (asr, mt) = {
            let mut p = self.parts.lock();
            (p.asr.take(), p.mt.take())
        };
        if let Some(h) = asr {
            let _ = h.join();
        }
        if let Some(h) = mt {
            let _ = h.join();
        }
    }

    /// Stop the capture only: queued audio is still transcribed and
    /// translated, then the threads exit (see `join`).
    pub fn finish_input(&self) {
        self.parts.lock().capture.take();
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.startup.take() {
            let _ = h.join();
        }
        let mut p = self.parts.lock();
        p.capture.take();
        let (asr, mt) = (p.asr.take(), p.mt.take());
        drop(p);
        if let Some(h) = asr {
            let _ = h.join();
        }
        if let Some(h) = mt {
            let _ = h.join();
        }
    }
}

fn startup(settings: &Settings, input: Input, caps: &Shared, notify: &Notify, stop: &Arc<AtomicBool>, parts: &Arc<Mutex<Parts>>) -> Result<()> {
    let progress: Progress = {
        let (caps, notify) = (caps.clone(), notify.clone());
        Arc::new(move |what: &str, done: u64, total: u64| {
            let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
            let label = if total > 0 {
                format!("downloading {what} ({:.0} / {:.0} MB)", done as f64 / 1e6, total as f64 / 1e6)
            } else {
                what.to_string()
            };
            caps.lock().progress = Some((label.clone(), frac));
            notify(Notice::Status(label));
        })
    };
    let vad = models::ensure(models::SILERO_VAD, &progress)?;
    let asr_model = models::ensure(models::asr_asset(settings.asr_engine), &progress)?;
    let mt_model = models::ensure(models::mt_asset(settings.mt_model), &progress)?;
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    let (asr_threads, mt_threads) = settings.thread_split();
    progress("starting translator", 0, 0);
    let server = mt::start_server(&mt_model, settings.use_gpu, mt_threads, &progress)?;
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }

    let (audio_tx, audio_rx) = crossbeam_channel::unbounded();
    let (ev_tx, ev_rx) = crossbeam_channel::unbounded();
    let language = if settings.asr_engine == AsrEngine::Nemotron { settings.asr_language.clone() } else { "auto".into() };
    let asr_cfg = AsrConfig {
        engine: settings.asr_engine,
        model: asr_model,
        vad,
        language,
        att_right: settings.att_right,
        threads: asr_threads,
        gpu: settings.use_gpu,
        pause_ms: settings.pause_ms,
        split: asr::SplitPolicy { max_chars: settings.max_caption_chars, clauses: settings.split_clauses },
    };
    let mt_cfg = MtConfig {
        model_kind: settings.mt_model,
        target_lang: settings.target_lang.clone(),
        live_partials: settings.live_partials,
        use_context: settings.use_context,
    };
    let asr_h = asr::spawn(asr_cfg, audio_rx, ev_tx.clone(), stop.clone());
    let mt_h = mt::spawn(mt_cfg, server, ev_rx, caps.clone(), notify.clone(), stop.clone());

    let status: audio::StatusFn = {
        let tx = ev_tx.clone();
        Arc::new(move |s: String| {
            let _ = tx.send(asr::AsrEvent::Status(s));
        })
    };
    drop(ev_tx);
    let capture = match input {
        Input::Capture(sel) => audio::start(&sel, audio_tx, status)?,
        Input::Wav { path, realtime, done } => audio::file::start(&path, audio_tx, realtime, done)?,
    };
    caps.lock().progress = None;
    notify(Notice::Status(LISTENING.into()));
    let mut p = parts.lock();
    p.capture = Some(capture);
    p.asr = Some(asr_h);
    p.mt = Some(mt_h);
    Ok(())
}
