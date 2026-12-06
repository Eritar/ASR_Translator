//! Offline models (Parakeet v3, Qwen3-ASR) made live: VAD opens a speech
//! segment, the growing segment is re-decoded every `interval` for a partial
//! caption, and decoded once more when the speaker pauses for the final one.
//! Decodes are synchronous, so the loop paces itself: audio that arrives
//! during a slow decode is batched into the next iteration.
//!
//! Continuous speech is still cut into sentences / clauses: once a complete
//! piece has come out the same in two consecutive decodes it is emitted as
//! a final caption. Parakeet gives word timestamps, so that piece's audio is
//! dropped from the segment; Qwen3-ASR doesn't, so its text is remembered
//! and skipped in later decodes of the same audio.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::Sender;
use transcribe_cpp::{RunOptions, Session, TimestampKind};

use super::vad::{FRAME_MS, Vad};
use super::{AsrConfig, AsrEvent, Batcher, SplitPolicy, alnum_count, clean_text, skip_alnum};
use crate::config::AsrEngine;

const PREROLL: usize = 8_000; // 0.5 s
const MAX_SEGMENT: usize = 10 * 16_000;
const SAMPLES_PER_FRAME: usize = (16 * FRAME_MS) as usize;

struct Decoded {
    text: String,
    /// (end of word, start of next word) boundaries: (letters so far, ms).
    boundaries: Vec<(usize, i64)>,
}

/// Emits captions for the current segment.
struct Out<'a> {
    ev: &'a Sender<AsrEvent>,
    split: SplitPolicy,
    id: u64,
    audio_ms: u64,
    last_partial: String,
}

impl Out<'_> {
    fn final_(&mut self, text: &str) {
        let text = text.trim();
        if alnum_count(text) == 0 {
            return;
        }
        let _ = self.ev.send(AsrEvent::Final { id: self.id, text: text.to_string(), audio_ms: self.audio_ms });
        self.id += 1;
        self.last_partial.clear();
    }

    /// Emit all of `text` as finals, cut by the split policy.
    fn final_all(&mut self, mut text: &str) {
        while let Some(cut) = self.split.split_point(text).filter(|&c| c > 0 && c < text.len()) {
            self.final_(&text[..cut]);
            text = text[cut..].trim_start();
        }
        self.final_(text);
    }

    fn partial(&mut self, text: &str) {
        let text = text.trim();
        if !text.is_empty() && text != self.last_partial {
            self.last_partial = text.to_string();
            let _ = self.ev.send(AsrEvent::Partial { id: self.id, text: text.to_string(), audio_ms: self.audio_ms });
        }
    }
}

pub fn run(session: &mut Session, vad: &mut Vad, cfg: &AsrConfig, src: &Batcher, ev: &Sender<AsrEvent>) -> Result<()> {
    let words = cfg.engine == AsrEngine::Parakeet;
    // Both offline families autodetect the language.
    let opts = RunOptions { timestamps: if words { TimestampKind::Word } else { TimestampKind::None }, ..Default::default() };
    let base_interval = Duration::from_millis(match cfg.engine {
        AsrEngine::Qwen3 => 800,
        _ => 400,
    });
    // Re-decoding is skipped while behind, and spaced out when decodes are
    // slow, so a slow CPU degrades to fewer partials instead of lagging.
    let mut interval = base_interval;
    let mut out = Out { ev, split: cfg.split, id: 0, audio_ms: 0, last_partial: String::new() };
    let mut preroll: VecDeque<f32> = VecDeque::with_capacity(PREROLL * 2);
    let mut seg: Vec<f32> = Vec::new();
    // VAD probability per 32 ms frame of `seg` (for choosing a cut point).
    let mut seg_probs: Vec<f32> = Vec::new();
    let mut in_seg = false;
    let mut last_decode = Instant::now();
    // Letters of `seg`'s transcript already emitted (audio not dropped).
    let mut committed = 0usize;
    // Uncommitted text of the previous decode, to check stability.
    let mut prev_rest = String::new();

    let mut decode = |pcm: &[f32]| -> Result<Decoded> {
        let t = session.run(pcm, &opts)?;
        let mut boundaries = Vec::new();
        let mut letters = 0;
        for (i, w) in t.words.iter().enumerate() {
            letters += alnum_count(&w.text);
            let at = t.words.get(i + 1).map_or(w.t1_ms, |n| (w.t1_ms + n.t0_ms) / 2);
            boundaries.push((letters, at));
        }
        Ok(Decoded { text: clean_text(t.text.trim()), boundaries })
    };

    loop {
        let Some(chunk) = src.next() else { break };
        out.audio_ms += chunk.len() as u64 / 16;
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
            let d = decode(&seg)?;
            out.final_all(skip_alnum(&d.text, committed));
            in_seg = false;
            seg.clear();
            seg_probs.clear();
            committed = 0;
            prev_rest.clear();
        } else if seg.len() >= MAX_SEGMENT {
            // Cut at the least speech-like frame in the last ~4 s.
            let n = seg_probs.len();
            let lo = n.saturating_sub(4_000 / FRAME_MS as usize);
            let hi = n.saturating_sub(500 / FRAME_MS as usize).max(lo + 1);
            let best = (lo..hi.min(n)).min_by(|&a, &b| seg_probs[a].total_cmp(&seg_probs[b])).unwrap_or(n);
            let cut = (best * SAMPLES_PER_FRAME).min(seg.len());
            let d = decode(&seg[..cut])?;
            out.final_all(skip_alnum(&d.text, committed));
            seg.drain(..cut);
            seg_probs.drain(..best.min(seg_probs.len()));
            committed = 0;
            prev_rest.clear();
            last_decode = Instant::now();
        } else if last_decode.elapsed() >= interval && seg.len() >= 8_000 && src.backlog() < 4_000 {
            let t = Instant::now();
            let d = decode(&seg)?;
            last_decode = Instant::now();
            interval = base_interval.max(t.elapsed() * 2);

            // Commit complete pieces that match the previous decode.
            let mut rest = skip_alnum(&d.text, committed).to_string();
            let mut newly = 0;
            while let Some(cut) = out.split.split_point(&rest).filter(|&c| c < rest.len()) {
                let head = rest[..cut].trim().to_string();
                if alnum_count(&head) == 0 || !prev_rest.starts_with(&head) {
                    break;
                }
                out.final_(&head);
                newly += alnum_count(&head);
                rest = rest[cut..].trim_start().to_string();
            }
            if newly > 0 {
                committed += newly;
                // Drop the committed audio when we know where it ends.
                if let Some(&(_, ms)) = d.boundaries.iter().find(|(letters, _)| *letters == committed) {
                    let cut = ((ms.max(0) as usize) * 16).min(seg.len());
                    let frames = cut / SAMPLES_PER_FRAME;
                    let cut = frames * SAMPLES_PER_FRAME;
                    seg.drain(..cut);
                    seg_probs.drain(..frames.min(seg_probs.len()));
                    committed = 0;
                }
            }
            prev_rest = rest.clone();
            out.partial(&rest);
        }
    }
    if in_seg && !seg.is_empty() {
        let d = decode(&seg)?;
        out.final_all(skip_alnum(&d.text, committed));
    }
    Ok(())
}
