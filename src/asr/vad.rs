//! Streaming Silero VAD (via transcribe.cpp) with hysteresis, reporting how
//! long the current run of speech / silence has lasted.

use anyhow::Result;
use transcribe_cpp::{Backend, Model, ModelOptions, VadSession, VadSessionOptions};

/// Silero frame: 512 samples at 16 kHz.
pub const FRAME_MS: u32 = 32;

pub struct Vad {
    _model: Model,
    sess: VadSession,
    threshold: f32,
    neg_threshold: f32,
    speaking: bool,
    /// Consecutive speech / silence time in the current state (ms).
    pub speech_ms: u32,
    pub silence_ms: u32,
    /// Frames scored so far.
    pub frames: i64,
    /// Probability of each frame since the last `take_probs`.
    probs: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VadState {
    /// Speech started during this feed.
    pub onset: bool,
    /// Current run of silence (0 while speaking).
    pub silence_ms: u32,
}

impl Vad {
    pub fn new(path: &std::path::Path) -> Result<Vad> {
        // AUTO resolves to CPU for VAD models (reference fidelity).
        let model = Model::load_with(path, &ModelOptions { backend: Backend::Cpu, ..Default::default() })?;
        let sess = model.vad_session_with(&VadSessionOptions { n_threads: 1 })?;
        Ok(Vad {
            _model: model,
            sess,
            threshold: 0.5,
            neg_threshold: 0.35,
            speaking: false,
            speech_ms: 0,
            silence_ms: 10_000,
            frames: 0,
            probs: Vec::new(),
        })
    }

    pub fn feed(&mut self, pcm: &[f32]) -> Result<VadState> {
        let r = self.sess.stream_feed(pcm)?;
        let mut onset = false;
        for &p in &r.probs {
            self.frames += 1;
            self.probs.push(p);
            let speech = if self.speaking { p >= self.neg_threshold } else { p >= self.threshold };
            if speech {
                self.speech_ms += FRAME_MS;
                self.silence_ms = 0;
                // Require ~64 ms of speech before declaring onset (clicks).
                if !self.speaking && self.speech_ms >= 2 * FRAME_MS {
                    self.speaking = true;
                    onset = true;
                }
            } else {
                self.silence_ms += FRAME_MS;
                if self.silence_ms >= 3 * FRAME_MS {
                    self.speech_ms = 0;
                    self.speaking = false;
                }
            }
        }
        Ok(VadState { onset, silence_ms: self.silence_ms })
    }

    /// Per-frame probabilities accumulated since the last call.
    pub fn take_probs(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.probs)
    }
}
