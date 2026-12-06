//! Offline models (Parakeet v3, Qwen3-ASR) made live: VAD opens a speech
//! segment, the growing segment is re-decoded every `interval` for a partial
//! caption, and decoded once more when the speaker pauses for the final one.
//! Decodes are synchronous, so the loop paces itself: audio that arrives
//! during a slow decode is batched into the next iteration.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::Sender;
use transcribe_cpp::{RunOptions, Session};

use super::vad::{FRAME_MS, Vad};
use super::{AsrConfig, AsrEvent, Batcher, clean_text};
use crate::config::AsrEngine;

const PREROLL: usize = 8_000; // 0.5 s
const MAX_SEGMENT: usize = 10 * 16_000;
const SAMPLES_PER_FRAME: usize = (16 * FRAME_MS) as usize;

pub fn run(session: &mut Session, vad: &mut Vad, cfg: &AsrConfig, src: &Batcher, ev: &Sender<AsrEvent>) -> Result<()> {
    // Both offline families autodetect the language.
    let opts = RunOptions::default();
    let base_interval = Duration::from_millis(match cfg.engine {
        AsrEngine::Qwen3 => 800,
        _ => 400,
    });
    // Re-decoding is skipped while behind, and spaced out when decodes are
    // slow, so a slow CPU degrades to fewer partials instead of lagging.
    let mut interval = base_interval;
    let mut id = 0u64;
    let mut audio_ms = 0u64;
    let mut preroll: VecDeque<f32> = VecDeque::with_capacity(PREROLL * 2);
    let mut seg: Vec<f32> = Vec::new();
    // VAD probability per 32 ms frame of `seg` (for choosing a cut point).
    let mut seg_probs: Vec<f32> = Vec::new();
    let mut in_seg = false;
    let mut last_decode = Instant::now();
    let mut last_partial = String::new();

    let mut decode = |pcm: &[f32]| -> Result<String> { Ok(clean_text(session.run(pcm, &opts)?.text.trim())) };

    loop {
        let Some(chunk) = src.next() else { break };
        audio_ms += chunk.len() as u64 / 16;
        let v = vad.feed(&chunk)?;
        let probs = vad.take_probs();
        if !in_seg {
            preroll.extend(chunk);
            let excess = preroll.len().saturating_sub(PREROLL);
            preroll.drain(..excess);
            if v.onset {
                in_seg = true;
                seg = preroll.drain(..).collect();
                seg_probs = vec![1.0; seg.len() / SAMPLES_PER_FRAME];
                last_decode = Instant::now();
            }
            continue;
        }
        seg.extend_from_slice(&chunk);
        seg_probs.extend(probs);

        if v.silence_ms >= cfg.pause_ms {
            let text = decode(&seg)?;
            if !text.is_empty() {
                let _ = ev.send(AsrEvent::Final { id, text, audio_ms });
                id += 1;
            }
            in_seg = false;
            last_partial.clear();
            seg.clear();
            seg_probs.clear();
        } else if seg.len() >= MAX_SEGMENT {
            // Cut at the least speech-like frame in the last ~4 s.
            let n = seg_probs.len();
            let lo = n.saturating_sub(4_000 / FRAME_MS as usize);
            let hi = n.saturating_sub(500 / FRAME_MS as usize).max(lo + 1);
            let best = (lo..hi.min(n)).min_by(|&a, &b| seg_probs[a].total_cmp(&seg_probs[b])).unwrap_or(n);
            let cut = (best * SAMPLES_PER_FRAME).min(seg.len());
            let text = decode(&seg[..cut])?;
            if !text.is_empty() {
                let _ = ev.send(AsrEvent::Final { id, text, audio_ms });
                id += 1;
            }
            seg.drain(..cut);
            seg_probs.drain(..best.min(seg_probs.len()));
            last_partial.clear();
            last_decode = Instant::now();
        } else if last_decode.elapsed() >= interval && seg.len() >= 8_000 && src.backlog() < 4_000 {
            let t = Instant::now();
            let text = decode(&seg)?;
            last_decode = Instant::now();
            interval = base_interval.max(t.elapsed() * 2);
            if !text.is_empty() && text != last_partial {
                last_partial = text.clone();
                let _ = ev.send(AsrEvent::Partial { id, text, audio_ms });
            }
        }
    }
    if in_seg && !seg.is_empty() {
        let text = decode(&seg)?;
        if !text.is_empty() {
            let _ = ev.send(AsrEvent::Final { id, text, audio_ms });
        }
    }
    Ok(())
}
