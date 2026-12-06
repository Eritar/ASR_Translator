//! WAV file source for testing: plays a file into the pipeline at real-time
//! pace (or as fast as possible), as if it were captured live.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossbeam_channel::Sender;

use super::{Capture, Sink};

pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32, usize)> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = r.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    Ok((samples, spec.sample_rate, spec.channels as usize))
}

/// Play `path` into `tx`. `lead_silence_s` of silence is prepended and
/// `tail_silence_s` appended so utterance-end logic triggers.
pub fn start(path: &Path, tx: Sender<Vec<f32>>, realtime: bool, done: crossbeam_channel::Sender<()>) -> Result<Capture> {
    let (samples, rate, channels) = read_wav(path)?;
    Ok(Capture::spawn("wav-source", move |stop| {
        let mut sink = Sink::new(rate, channels, tx);
        let block = (rate as usize / 50) * channels; // 20 ms
        let silence = vec![0.0f32; block];
        let t0 = Instant::now();
        let mut sent_frames = 0usize;
        let lead = 50; // 1 s
        let tail = 150; // 3 s
        let blocks = std::iter::repeat_n(&silence[..], lead)
            .chain(samples.chunks(block))
            .chain(std::iter::repeat_n(&silence[..], tail));
        for b in blocks {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            if !sink.push(b) {
                break;
            }
            sent_frames += b.len() / channels;
            if realtime {
                let due = Duration::from_secs_f64(sent_frames as f64 / rate as f64);
                if let Some(wait) = due.checked_sub(t0.elapsed()) {
                    std::thread::sleep(wait);
                }
            }
        }
        let _ = done.send(());
    }))
}
