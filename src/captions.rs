//! Caption state shared between the pipeline threads and the UI.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;

#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub id: u64,
    pub src: String,
    pub src_final: bool,
    /// Translation as displayed (see `set_translation` for the anti-flicker
    /// rule).
    pub tgt: String,
    pub tgt_final: bool,
    /// Translation is currently being generated.
    pub tgt_streaming: bool,
}

#[derive(Default)]
pub struct Captions {
    pub entries: VecDeque<Entry>,
    pub status: String,
    pub error: Option<String>,
    /// Download / load progress (0..1) with a label, while starting up.
    pub progress: Option<(String, f32)>,
    pub history: usize,
    /// Last measured translation time (ms) of a finished caption.
    pub mt_ms: Option<u32>,
}

pub type Shared = Arc<Mutex<Captions>>;

/// Something happened that an observer (UI repaint, headless log) may want.
#[derive(Clone, Debug)]
pub enum Notice {
    Source { id: u64, text: String, is_final: bool, audio_ms: u64 },
    Translation { id: u64, text: String, is_final: bool, aborted: bool, first_ms: u32, total_ms: u32 },
    Status(String),
    Error(String),
}

pub type Notify = Arc<dyn Fn(Notice) + Send + Sync>;

impl Captions {
    pub fn new(history: usize) -> Shared {
        Arc::new(Mutex::new(Captions { history, ..Default::default() }))
    }

    fn entry_mut(&mut self, id: u64) -> &mut Entry {
        if let Some(i) = self.entries.iter().position(|e| e.id == id) {
            return &mut self.entries[i];
        }
        let pos = self.entries.iter().position(|e| e.id > id).unwrap_or(self.entries.len());
        self.entries.insert(pos, Entry { id, ..Default::default() });
        self.trim();
        let i = self.entries.iter().position(|e| e.id == id).unwrap();
        &mut self.entries[i]
    }

    /// Keep the live caption plus `history` finished ones.
    fn trim(&mut self) {
        while self.entries.len() > self.history + 1 {
            self.entries.pop_front();
        }
    }

    pub fn set_source(&mut self, id: u64, text: &str, is_final: bool) {
        let e = self.entry_mut(id);
        e.src = text.to_string();
        e.src_final = is_final;
    }

    /// Update the translation of caption `id` with (possibly partial) model
    /// output. While a new translation streams in, keep showing the old one
    /// as long as the new text is just a prefix of it, so re-translations
    /// don't blank the line and retype it.
    pub fn set_translation(&mut self, id: u64, text: &str, done: bool, is_final: bool) {
        let Some(i) = self.entries.iter().position(|e| e.id == id) else { return };
        let e = &mut self.entries[i];
        if e.tgt_final && !is_final {
            return; // a late partial result must not replace the final one
        }
        let keep_old = !done && !e.tgt.is_empty() && e.tgt.starts_with(text);
        if !keep_old {
            e.tgt = text.to_string();
        }
        e.tgt_streaming = !done;
        if done && is_final {
            e.tgt_final = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_history_and_live() {
        let s = Captions::new(2);
        let mut c = s.lock();
        for id in 0..5 {
            c.set_source(id, "x", true);
        }
        assert_eq!(c.entries.iter().map(|e| e.id).collect::<Vec<_>>(), vec![2, 3, 4]);
    }

    #[test]
    fn retranslation_does_not_flicker() {
        let s = Captions::new(2);
        let mut c = s.lock();
        c.set_source(0, "hello world", false);
        c.set_translation(0, "Hallo Welt", true, false);
        c.set_translation(0, "Hal", false, true);
        assert_eq!(c.entries[0].tgt, "Hallo Welt");
        c.set_translation(0, "Hallo Welt, wie", false, true);
        assert_eq!(c.entries[0].tgt, "Hallo Welt, wie");
        c.set_translation(0, "Hallo Welt, wie geht's", true, true);
        c.set_translation(0, "stale partial", true, false);
        assert_eq!(c.entries[0].tgt, "Hallo Welt, wie geht's");
    }
}
