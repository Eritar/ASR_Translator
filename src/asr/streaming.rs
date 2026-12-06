//! Nemotron cache-aware streaming. A stream lives for one VAD utterance:
//! it starts at speech onset (with ~0.5 s pre-roll) and is finalized after
//! `pause_ms` of silence. Within an utterance, captions are cut at sentence
//! ends. The cut uses committed + tentative text: for this cache-aware RNN-T
//! the hypothesis is append-only (verified over hundreds of revisions), and
//! the library's commit policy stops committing after the first sentence.

use std::collections::VecDeque;

use anyhow::Result;
use crossbeam_channel::Sender;
use transcribe_cpp::{ParakeetStreamOptions, RunOptions, Session, StreamExtension, StreamOptions};

use super::vad::Vad;
use super::{AsrConfig, AsrEvent, Batcher, clean_text, max_chars, sentence_end, soft_split};

const PREROLL: usize = 8_000; // 0.5 s

/// Turns successive stream snapshots of one utterance into captions.
struct Segmenter<'a> {
    ev: &'a Sender<AsrEvent>,
    id: u64,
    /// Byte offset into the utterance's text already emitted as final
    /// captions.
    cursor: usize,
    last_partial: String,
}

impl Segmenter<'_> {
    fn update(&mut self, full: &str, audio_ms: u64) {
        if full.len() < self.cursor {
            return; // never happens for an append-only hypothesis
        }
        loop {
            let rest = &full[self.cursor..];
            let cut = sentence_end(rest).or_else(|| {
                let lim = max_chars(rest);
                (rest.chars().count() > lim).then(|| soft_split(rest, lim))
            });
            let Some(cut) = cut else { break };
            self.emit_final(rest[..cut].trim(), audio_ms);
            self.cursor += cut;
        }
        let partial = full[self.cursor..].trim();
        if !partial.is_empty() && partial != self.last_partial {
            self.last_partial = partial.to_string();
            let _ = self.ev.send(AsrEvent::Partial { id: self.id, text: clean_text(partial), audio_ms });
        }
    }

    fn finish(&mut self, full: &str, audio_ms: u64) {
        let rest = full.get(self.cursor..).unwrap_or("").trim().to_string();
        self.emit_final(&rest, audio_ms);
        self.cursor = 0;
    }

    fn emit_final(&mut self, text: &str, audio_ms: u64) {
        if text.is_empty() {
            return;
        }
        let _ = self.ev.send(AsrEvent::Final { id: self.id, text: clean_text(text), audio_ms });
        self.id += 1;
        self.last_partial.clear();
    }
}

pub fn run(session: &mut Session, vad: &mut Vad, cfg: &AsrConfig, src: &Batcher, ev: &Sender<AsrEvent>) -> Result<()> {
    let run_opts = RunOptions { language: Some(cfg.language.clone()), ..Default::default() };
    let stream_opts = StreamOptions {
        family: Some(StreamExtension::ParakeetStream(ParakeetStreamOptions { att_context_right: Some(cfg.att_right) })),
        ..Default::default()
    };
    let mut seg = Segmenter { ev, id: 0, cursor: 0, last_partial: String::new() };
    let mut preroll: VecDeque<f32> = VecDeque::with_capacity(PREROLL * 2);
    let mut audio_ms: u64 = 0;

    'outer: loop {
        // Idle: wait for speech, keeping a short pre-roll.
        loop {
            let Some(chunk) = src.next() else { break 'outer };
            audio_ms += chunk.len() as u64 / 16;
            let v = vad.feed(&chunk)?;
            preroll.extend(chunk);
            let excess = preroll.len().saturating_sub(PREROLL);
            preroll.drain(..excess);
            if v.onset {
                break;
            }
        }
        // One utterance.
        let mut stream = session.stream(&run_opts, &stream_opts)?;
        let pre: Vec<f32> = preroll.drain(..).collect();
        stream.feed(&pre)?;
        loop {
            let Some(chunk) = src.next() else {
                stream.finalize()?;
                seg.finish(&stream.text().full, audio_ms);
                break 'outer;
            };
            audio_ms += chunk.len() as u64 / 16;
            let v = vad.feed(&chunk)?;
            let upd = stream.feed(&chunk)?;
            if upd.committed_changed || upd.tentative_changed {
                let t = stream.text();
                log::trace!("stream rev {} committed {:?} | tentative {:?}", upd.revision, t.committed, t.tentative);
                seg.update(&format!("{}{}", t.committed, t.tentative), audio_ms);
            }
            if v.silence_ms >= cfg.pause_ms {
                stream.finalize()?;
                seg.finish(&stream.text().full, audio_ms);
                break;
            }
        }
    }
    Ok(())
}
