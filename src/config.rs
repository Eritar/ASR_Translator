//! Persistent user settings and the language tables.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsrEngine {
    /// Nemotron 3.5 ASR streaming 0.6B: cache-aware streaming, lowest latency.
    Nemotron,
    /// Parakeet TDT 0.6B v3: offline, most accurate on 25 European languages.
    Parakeet,
    /// Qwen3-ASR 0.6B: offline, strongest on Chinese/Japanese/Korean.
    Qwen3,
}

impl AsrEngine {
    pub const ALL: [AsrEngine; 3] = [AsrEngine::Nemotron, AsrEngine::Parakeet, AsrEngine::Qwen3];
    pub fn label(self) -> &'static str {
        match self {
            AsrEngine::Nemotron => "Nemotron 3.5 streaming (lowest latency)",
            AsrEngine::Parakeet => "Parakeet v3 (accurate, European)",
            AsrEngine::Qwen3 => "Qwen3-ASR 0.6B (CJK / Asian)",
        }
    }
    pub fn short_name(self) -> &'static str {
        match self {
            AsrEngine::Nemotron => "Nemotron",
            AsrEngine::Parakeet => "Parakeet v3",
            AsrEngine::Qwen3 => "Qwen3-ASR",
        }
    }
    pub fn is_streaming(self) -> bool {
        matches!(self, AsrEngine::Nemotron)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MtModel {
    HyMt3Q4,
    HyMt3Q8,
    /// Community fine-tune for live subtitles (zh/en/ja targets only).
    StreamRevise,
}

impl MtModel {
    pub const ALL: [MtModel; 3] = [MtModel::HyMt3Q4, MtModel::HyMt3Q8, MtModel::StreamRevise];
    pub fn label(self) -> &'static str {
        match self {
            MtModel::HyMt3Q4 => "Hy-MT3 1.8B Q4_K_M (fast)",
            MtModel::HyMt3Q8 => "Hy-MT3 1.8B Q8_0 (higher quality)",
            MtModel::StreamRevise => "Hy-MT3 StreamRevise (live, zh/en/ja only)",
        }
    }
}

/// Which audio to capture. `None` app = whole system output.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSel {
    /// Stable-ish identifier from `audio::list_sources` (pid / sink-input id).
    pub id: Option<String>,
    /// Display name, also used to re-find the app after a restart.
    pub name: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub source: SourceSel,
    pub asr_engine: AsrEngine,
    /// Nemotron locale ("en-US", ...) or "auto". Offline engines autodetect.
    pub asr_language: String,
    /// Target language code from [`TARGET_LANGS`].
    pub target_lang: String,
    pub use_gpu: bool,
    pub mt_model: MtModel,
    /// Translate in-progress captions too (lower latency, may flicker a bit).
    pub live_partials: bool,
    /// Feed the previous captions to the translator as background context.
    pub use_context: bool,
    /// Nemotron right-context frames: 0/3/6/13 = 0/240/480/1040 ms lookahead.
    pub att_right: i32,
    /// Silence that ends an utterance (ms).
    pub pause_ms: u32,
    pub font_size: f32,
    pub opacity: f32,
    /// Finished captions kept on screen above the live one.
    pub history: usize,
    /// 0 = automatic.
    pub asr_threads: i32,
    /// 0 = automatic.
    pub mt_threads: i32,
    pub show_original: bool,
    /// Longest caption (characters, Latin text; CJK gets 40%) before it is
    /// cut even without a sentence end.
    pub max_caption_chars: usize,
    /// Cut long sentences at commas / semicolons too.
    pub split_clauses: bool,
    /// Font family for captions ("" = built-in).
    pub caption_font: String,
    /// Size of the original (source-language) text.
    pub orig_font_size: f32,
    pub text_color: [u8; 3],
    pub orig_color: [u8; 3],
    pub bg_color: [u8; 3],
    /// Dark drop shadow behind the text (readable on a clear background).
    pub text_shadow: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            source: SourceSel::default(),
            asr_engine: AsrEngine::Nemotron,
            asr_language: "auto".into(),
            target_lang: "en".into(),
            use_gpu: false,
            mt_model: MtModel::HyMt3Q4,
            live_partials: true,
            use_context: true,
            att_right: 3,
            pause_ms: 600,
            font_size: 26.0,
            opacity: 0.78,
            history: 2,
            asr_threads: 0,
            mt_threads: 0,
            show_original: true,
            max_caption_chars: 100,
            split_clauses: true,
            caption_font: String::new(),
            orig_font_size: 16.0,
            text_color: [255, 255, 255],
            orig_color: [190, 190, 190],
            bg_color: [0, 0, 0],
            text_shadow: true,
        }
    }
}

pub fn dirs() -> directories::ProjectDirs {
    directories::ProjectDirs::from("", "", "livecaption").expect("no home directory")
}

fn settings_path() -> PathBuf {
    dirs().config_dir().join("settings.json")
}

impl Settings {
    pub fn load() -> Settings {
        std::fs::read(settings_path())
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let p = settings_path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(b) = serde_json::to_vec_pretty(self) {
            let _ = std::fs::write(p, b);
        }
    }

    /// Threads for the speech engine and the translator, so they do not
    /// fight over cores (both are compute bound on CPU).
    pub fn thread_split(&self) -> (i32, i32) {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as i32;
        let asr = if self.asr_threads > 0 { self.asr_threads } else { (n / 3).clamp(1, 4) };
        let mt = if self.mt_threads > 0 { self.mt_threads } else { ((n - asr) * 3 / 4).clamp(1, 8) };
        (asr, mt)
    }
}

/// Locales Nemotron 3.5 streaming accepts (`--language`), plus "auto".
pub const NEMOTRON_LOCALES: &[(&str, &str)] = &[
    ("auto", "Auto-detect"),
    ("en-US", "English (US)"),
    ("en-GB", "English (UK)"),
    ("es-US", "Spanish (US)"),
    ("es-ES", "Spanish (Spain)"),
    ("fr-FR", "French"),
    ("fr-CA", "French (Canada)"),
    ("it-IT", "Italian"),
    ("pt-BR", "Portuguese (Brazil)"),
    ("pt-PT", "Portuguese (Portugal)"),
    ("nl-NL", "Dutch"),
    ("de-DE", "German"),
    ("tr-TR", "Turkish"),
    ("ru-RU", "Russian"),
    ("ar-AR", "Arabic"),
    ("hi-IN", "Hindi"),
    ("ja-JP", "Japanese"),
    ("ko-KR", "Korean"),
    ("vi-VN", "Vietnamese"),
    ("uk-UA", "Ukrainian"),
    ("pl-PL", "Polish"),
    ("sv-SE", "Swedish"),
    ("cs-CZ", "Czech"),
    ("nb-NO", "Norwegian Bokmål"),
    ("da-DK", "Danish"),
    ("bg-BG", "Bulgarian"),
    ("fi-FI", "Finnish"),
    ("hr-HR", "Croatian"),
    ("sk-SK", "Slovak"),
    ("zh-CN", "Chinese (Mandarin)"),
    ("hu-HU", "Hungarian"),
    ("ro-RO", "Romanian"),
    ("et-EE", "Estonian"),
];

/// Hy-MT3 target languages: (code, English name used in the prompt, Chinese
/// name used by the StreamRevise prompt — only zh/en/ja are trained there).
pub const TARGET_LANGS: &[(&str, &str, &str)] = &[
    ("en", "English", "英语"),
    ("zh", "Chinese", "中文"),
    ("zh-TR", "Traditional Chinese", "繁体中文"),
    ("yue", "Cantonese", "粤语"),
    ("ja", "Japanese", "日语"),
    ("ko", "Korean", "韩语"),
    ("es", "Spanish", "西班牙语"),
    ("fr", "French", "法语"),
    ("de", "German", "德语"),
    ("it", "Italian", "意大利语"),
    ("pt", "Portuguese", "葡萄牙语"),
    ("ru", "Russian", "俄语"),
    ("uk", "Ukrainian", "乌克兰语"),
    ("pl", "Polish", "波兰语"),
    ("cs", "Czech", "捷克语"),
    ("nl", "Dutch", "荷兰语"),
    ("sv", "Swedish", "瑞典语"),
    ("da", "Danish", "丹麦语"),
    ("nb", "Norwegian Bokmål", "书面挪威语"),
    ("fi", "Finnish", "芬兰语"),
    ("el", "Greek", "希腊语"),
    ("hu", "Hungarian", "匈牙利语"),
    ("ro", "Romanian", "罗马尼亚语"),
    ("bg", "Bulgarian", "保加利亚语"),
    ("sr", "Serbian", "塞尔维亚语"),
    ("hr", "Croatian", "克罗地亚语"),
    ("sk", "Slovak", "斯洛伐克语"),
    ("sl", "Slovenian", "斯洛文尼亚语"),
    ("lt", "Lithuanian", "立陶宛语"),
    ("lv", "Latvian", "拉脱维亚语"),
    ("et", "Estonian", "爱沙尼亚语"),
    ("tr", "Turkish", "土耳其语"),
    ("ar", "Arabic", "阿拉伯语"),
    ("he", "Hebrew", "希伯来语"),
    ("fa", "Persian", "波斯语"),
    ("hi", "Hindi", "印地语"),
    ("bn", "Bengali", "孟加拉语"),
    ("ur", "Urdu", "乌尔都语"),
    ("ta", "Tamil", "泰米尔语"),
    ("te", "Telugu", "泰卢固语"),
    ("mr", "Marathi", "马拉地语"),
    ("gu", "Gujarati", "古吉拉特语"),
    ("th", "Thai", "泰语"),
    ("vi", "Vietnamese", "越南语"),
    ("id", "Indonesian", "印尼语"),
    ("ms", "Malay", "马来语"),
    ("tl", "Filipino", "菲律宾语"),
    ("km", "Khmer", "高棉语"),
    ("my", "Burmese", "缅甸语"),
    ("ca", "Catalan", "加泰罗尼亚语"),
    ("eu", "Basque", "巴斯克语"),
    ("gl", "Galician", "加利西亚语"),
    ("ga", "Irish", "爱尔兰语"),
    ("cy", "Welsh", "威尔士语"),
    ("is", "Icelandic", "冰岛语"),
    ("sq", "Albanian", "阿尔巴尼亚语"),
    ("mk", "Macedonian", "马其顿语"),
    ("be", "Belarusian", "白俄罗斯语"),
    ("ka", "Georgian", "格鲁吉亚语"),
    ("hy", "Armenian", "亚美尼亚语"),
    ("az", "Azerbaijani", "阿塞拜疆语"),
    ("kk-Cyrl", "Kazakh", "哈萨克语"),
    ("uz", "Uzbek", "乌兹别克语"),
    ("sw", "Swahili", "斯瓦希里语"),
    ("am", "Amharic", "阿姆哈拉语"),
    ("af", "Afrikaans", "南非荷兰语"),
    ("ne", "Nepali", "尼泊尔语"),
    ("si", "Sinhala", "僧伽罗语"),
    ("pa", "Punjabi", "旁遮普语"),
    ("kn", "Kannada", "卡纳达语"),
    ("ml", "Malayalam", "马拉雅拉姆语"),
    ("lo", "Lao", "老挝语"),
    ("mn-Cyrl", "Mongolian", "蒙古语"),
    ("eo", "Esperanto", "世界语"),
];

pub fn target_lang(code: &str) -> (&'static str, &'static str, &'static str) {
    TARGET_LANGS
        .iter()
        .copied()
        .find(|(c, _, _)| c.eq_ignore_ascii_case(code))
        .unwrap_or(TARGET_LANGS[0])
}

/// Engine suggestion for a source locale (Nemotron is weak on Chinese).
pub fn suggested_engine(locale: &str) -> Option<AsrEngine> {
    let lang = locale.split('-').next().unwrap_or("");
    match lang {
        "zh" | "ja" | "ko" | "yue" | "th" => Some(AsrEngine::Qwen3),
        _ => None,
    }
}
