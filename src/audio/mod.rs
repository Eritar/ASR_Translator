//! Audio capture: per-application or whole-system output, delivered as
//! 16 kHz mono f32 chunks (~20 ms) on a channel.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use anyhow::Result;
use crossbeam_channel::Sender;

use crate::config::SourceSel;

pub mod file;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

pub const RATE: u32 = 16_000;
/// Samples per chunk sent downstream (20 ms).
const CHUNK: usize = 320;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceInfo {
    /// `None` = whole system.
    pub id: Option<String>,
    pub name: String,
}

impl SourceInfo {
    pub fn system() -> SourceInfo {
        SourceInfo { id: None, name: "Whole system (all apps)".into() }
    }
}

/// System entry first, then apps currently playing audio.
pub fn list_sources() -> Vec<SourceInfo> {
    let mut v = vec![SourceInfo::system()];
    #[cfg(target_os = "linux")]
    v.extend(linux::list_apps().unwrap_or_else(|e| {
        log::warn!("listing apps: {e:#}");
        vec![]
    }));
    #[cfg(windows)]
    v.extend(windows::list_apps().unwrap_or_else(|e| {
        log::warn!("listing apps: {e:#}");
        vec![]
    }));
    #[cfg(target_os = "macos")]
    v.extend(macos::list_apps().unwrap_or_else(|e| {
        log::warn!("listing apps: {e:#}");
        vec![]
    }));
    v
}

/// Running capture; stops when dropped.
pub struct Capture {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Capture {
    pub fn spawn(name: &str, f: impl FnOnce(Arc<AtomicBool>) + Send + 'static) -> Capture {
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        let handle = std::thread::Builder::new().name(name.into()).spawn(move || f(s)).expect("spawn capture thread");
        Capture { stop, handle: Some(handle) }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Status messages from a capture thread (shown in the UI).
pub type StatusFn = Arc<dyn Fn(String) + Send + Sync>;

pub fn start(sel: &SourceSel, tx: Sender<Vec<f32>>, status: StatusFn) -> Result<Capture> {
    #[cfg(target_os = "linux")]
    return linux::start(sel, tx, status);
    #[cfg(windows)]
    return windows::start(sel, tx, status);
    #[cfg(target_os = "macos")]
    return macos::start(sel, tx, status);
    #[allow(unreachable_code)]
    {
        let _ = (sel, tx, status);
        anyhow::bail!("audio capture is not supported on this platform")
    }
}

/// Converts interleaved device audio to 16 kHz mono chunks and sends them.
pub struct Sink {
    rs: Resampler,
    tx: Sender<Vec<f32>>,
    buf: Vec<f32>,
}

impl Sink {
    pub fn new(in_rate: u32, channels: usize, tx: Sender<Vec<f32>>) -> Sink {
        Sink { rs: Resampler::new(in_rate, channels), tx, buf: Vec::with_capacity(CHUNK * 4) }
    }

    /// Returns false once the receiver is gone.
    pub fn push(&mut self, interleaved: &[f32]) -> bool {
        self.rs.process(interleaved, &mut self.buf);
        if self.buf.len() >= CHUNK {
            let chunk = std::mem::replace(&mut self.buf, Vec::with_capacity(CHUNK * 4));
            return self.tx.send(chunk).is_ok();
        }
        true
    }
}

/// Windowed-sinc resampler (any rate → 16 kHz) with downmix to mono.
/// Low-passes below the output Nyquist so 44.1/48 kHz input doesn't alias.
pub struct Resampler {
    channels: usize,
    passthrough: bool,
    /// Input samples advanced per output sample.
    step: f64,
    /// Position of the next output sample, in `hist` indices.
    pos: f64,
    hist: Vec<f32>,
    half: usize,
    /// Normalised cutoff (fraction of the input Nyquist).
    fc: f64,
}

impl Resampler {
    pub fn new(in_rate: u32, channels: usize) -> Resampler {
        let step = in_rate as f64 / RATE as f64;
        let fc = (1.0 / step).min(1.0) * 0.92;
        let half = (12.0 / fc).ceil() as usize;
        Resampler {
            channels: channels.max(1),
            passthrough: in_rate == RATE,
            step,
            pos: half as f64,
            hist: vec![0.0; half],
            half,
            fc,
        }
    }

    fn kernel(&self, t: f64) -> f64 {
        let x = t * self.fc;
        let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
        // Blackman window over [-half, half].
        let a = std::f64::consts::PI * t / self.half as f64;
        let w = 0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos();
        self.fc * sinc * w
    }

    pub fn process(&mut self, interleaved: &[f32], out: &mut Vec<f32>) {
        let ch = self.channels;
        let mono = interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32);
        if self.passthrough {
            out.extend(mono);
            return;
        }
        self.hist.extend(mono);
        let half = self.half as isize;
        while self.pos + (self.half as f64) < self.hist.len() as f64 {
            let c = self.pos.floor() as isize;
            let frac = self.pos - c as f64;
            let mut acc = 0.0f64;
            for k in (-half + 1)..=half {
                let i = c + k;
                if i >= 0 {
                    acc += self.hist[i as usize] as f64 * self.kernel(k as f64 - frac);
                }
            }
            out.push(acc as f32);
            self.pos += self.step;
        }
        let drop = (self.pos.floor() as usize).saturating_sub(self.half);
        if drop > 0 {
            self.hist.drain(..drop);
            self.pos -= drop as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_48k_sine_keeps_tone_and_rate() {
        let mut rs = Resampler::new(48_000, 2);
        let f = 440.0;
        let input: Vec<f32> = (0..48_000)
            .flat_map(|i| {
                let s = (2.0 * std::f32::consts::PI * f * i as f32 / 48_000.0).sin() * 0.5;
                [s, s]
            })
            .collect();
        let mut out = vec![];
        for c in input.chunks(960) {
            rs.process(c, &mut out);
        }
        assert!((out.len() as i64 - 16_000).abs() < 64, "len {}", out.len());
        // Compare against the ideal sine after the filter delay settles.
        let rms: f32 = (out[2000..15000].iter().map(|x| x * x).sum::<f32>() / 13000.0).sqrt();
        assert!((rms - 0.3536).abs() < 0.01, "rms {rms}");
    }

    #[test]
    fn resample_rejects_above_nyquist() {
        let mut rs = Resampler::new(48_000, 1);
        let input: Vec<f32> = (0..48_000).map(|i| (2.0 * std::f32::consts::PI * 12_000.0 * i as f32 / 48_000.0).sin()).collect();
        let mut out = vec![];
        rs.process(&input, &mut out);
        let rms: f32 = (out[2000..15000].iter().map(|x| x * x).sum::<f32>() / 13000.0).sqrt();
        assert!(rms < 0.01, "aliasing rms {rms}");
    }
}
