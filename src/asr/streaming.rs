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
use super::{AsrConfig, AsrEvent, Batcher, SplitPolicy, alnum_count, clean_text, skip_alnum};

const PREROLL: usize = 8_000; // 0.5 s

/// Turns successive stream snapshots of one utterance into captions.
struct Segmenter<'a> {
    ev: &'a Sender<AsrEvent>,
    split: SplitPolicy,
    id: u64,
    /// Letters/digits of the utterance's text already emitted as final
    /// captions. Counting letters rather than bytes keeps this valid even
    /// if the hypothesis is ever revised (no slicing inside a character).
    consumed: usize,
    last_partial: String,
}

impl Segmenter<'_> {
    fn update(&mut self, full: &str, audio_ms: u64) {
        loop {
            let rest = skip_alnum(full, self.consumed);
            let Some(cut) = self.split.split_point(rest) else { break };
            let head = rest[..cut].trim();
            if alnum_count(head) == 0 {
                break;
            }
            self.consumed += alnum_count(head);
            self.emit_final(head, audio_ms);
        }
        let partial = skip_alnum(full, self.consumed).trim();
        if !partial.is_empty() && partial != self.last_partial {
            self.last_partial = partial.to_string();
            let _ = self.ev.send(AsrEvent::Partial { id: self.id, text: clean_text(partial), audio_ms });
        }
    }

    fn finish(&mut self, full: &str, audio_ms: u64) {
        let rest = skip_alnum(full, self.consumed).trim().to_string();
        // Cut what's left the same way (no need to wait for more text now).
        let mut rest = rest.as_str();
        while let Some(cut) = self.split.split_point(rest).filter(|&c| c < rest.len()) {
            self.emit_final(rest[..cut].trim(), audio_ms);
            rest = rest[cut..].trim_start();
        }
        self.emit_final(rest, audio_ms);
        self.consumed = 0;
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

/// A stream that has run this long without a real pause is finalized at
/// the next short gap, to keep its state bounded.
const LONG_UTTERANCE_MS: u64 = 30_000;

pub fn run(session: &mut Session, vad: &mut Vad, cfg: &AsrConfig, src: &Batcher, ev: &Sender<AsrEvent>) -> Result<()> {
    // No hint = the model's auto-detect slot. (The stream API rejects the
    // literal "auto" even though the model card lists it.)
    let language = (!cfg.language.is_empty() && cfg.language != "auto").then(|| cfg.language.clone());
    let run_opts = RunOptions { language, ..Default::default() };
    let stream_opts = StreamOptions {
        family: Some(StreamExtension::ParakeetStream(ParakeetStreamOptions { att_context_right: Some(cfg.att_right) })),
        ..Default::default()
    };
    let mut seg = Segmenter { ev, split: cfg.split, id: 0, consumed: 0, last_partial: String::new() };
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
        let utt_start = audio_ms;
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
            let long = audio_ms - utt_start > LONG_UTTERANCE_MS && v.silence_ms >= 200;
            if v.silence_ms >= cfg.pause_ms || long {
                stream.finalize()?;
                seg.finish(&stream.text().full, audio_ms);
                break;
            }
        }
    }
    Ok(())
}
