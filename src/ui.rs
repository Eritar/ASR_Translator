//! The overlay: a borderless, translucent, always-on-top window showing the
//! last few captions (original + translation), with an in-window settings
//! panel. Drag anywhere to move; hover for the ⚙ / ✕ buttons.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use eframe::egui::{self, Align, Color32, CornerRadius, FontId, Layout, RichText, Sense, Stroke, Vec2};

use crate::audio::{self, SourceInfo};
use crate::captions::{Captions, Notify, Shared};
use crate::config::{self, AsrEngine, MtModel, Settings, SourceSel};
use crate::pipeline::{Input, Pipeline};

const CAPTION_SIZE: Vec2 = Vec2::new(960.0, 320.0);
const SETTINGS_SIZE: Vec2 = Vec2::new(620.0, 540.0);

pub fn run(settings: Settings, wav: Option<PathBuf>) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LiveCaption")
            .with_inner_size(CAPTION_SIZE)
            .with_min_inner_size([360.0, 100.0])
            .with_transparent(true)
            .with_decorations(false)
            .with_always_on_top(),
        ..Default::default()
    };
    eframe::run_native(
        "LiveCaption",
        options,
        Box::new(move |cc| {
            install_fonts(&cc.egui_ctx);
            Ok(Box::new(Overlay::new(cc.egui_ctx.clone(), settings, wav)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

struct Overlay {
    ctx: egui::Context,
    settings: Settings,
    /// Edited copy while the settings panel is open.
    draft: Settings,
    caps: Shared,
    pipeline: Option<Pipeline>,
    wav: Option<PathBuf>,
    show_settings: bool,
    sources: Vec<SourceInfo>,
}

impl Overlay {
    fn new(ctx: egui::Context, settings: Settings, wav: Option<PathBuf>) -> Overlay {
        let caps = Captions::new(settings.history);
        let mut o = Overlay {
            ctx,
            draft: settings.clone(),
            settings,
            caps,
            pipeline: None,
            wav,
            show_settings: false,
            sources: vec![],
        };
        o.restart();
        o
    }

    fn restart(&mut self) {
        if let Some(old) = self.pipeline.take() {
            // Joining can take a moment (finishing a translation, killing
            // llama-server): don't block the UI.
            std::thread::spawn(move || drop(old));
        }
        self.caps = Captions::new(self.settings.history);
        let ctx = self.ctx.clone();
        let notify: Notify = Arc::new(move |_| ctx.request_repaint());
        let input = match &self.wav {
            Some(p) => {
                let (tx, _rx) = crossbeam_channel::bounded(1);
                Input::Wav { path: p.clone(), realtime: true, done: tx }
            }
            None => Input::Capture(self.settings.source.clone()),
        };
        self.pipeline = Some(Pipeline::start(self.settings.clone(), input, self.caps.clone(), notify));
    }

    fn open_settings(&mut self, ctx: &egui::Context) {
        self.draft = self.settings.clone();
        self.sources = audio::list_sources();
        self.show_settings = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(SETTINGS_SIZE));
    }

    fn close_settings(&mut self, ctx: &egui::Context, apply: bool) {
        self.show_settings = false;
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(CAPTION_SIZE));
        if apply {
            let restart = needs_restart(&self.settings, &self.draft);
            self.settings = self.draft.clone();
            self.settings.save();
            if restart {
                self.restart();
            } else {
                self.caps.lock().history = self.settings.history;
            }
        }
    }

    fn captions_ui(&mut self, ui: &mut egui::Ui) {
        let s = &self.settings;
        let c = self.caps.lock();
        let big = FontId::proportional(s.font_size);
        let small = FontId::proportional((s.font_size * 0.62).max(11.0));
        let n = c.entries.len();
        if n == 0 {
            let msg = if c.progress.is_some() || c.error.is_some() { "" } else { "Listening…" };
            ui.label(RichText::new(msg).font(small.clone()).color(Color32::from_gray(150)));
        }
        for (i, e) in c.entries.iter().enumerate() {
            // Older captions fade.
            let age = (n - 1 - i) as f32;
            let fade = (1.0 - 0.28 * age).max(0.35);
            let white = Color32::from_white_alpha((255.0 * fade) as u8);
            let grey = Color32::from_gray(170).gamma_multiply(fade);
            if s.show_original && !e.src.is_empty() {
                let mut t = RichText::new(&e.src).font(small.clone()).color(grey);
                if !e.src_final {
                    t = t.italics();
                }
                ui.label(t);
            }
            let tgt = if e.tgt.is_empty() && !e.src.is_empty() { "…" } else { e.tgt.as_str() };
            let mut t = RichText::new(tgt).font(big.clone()).color(if e.tgt_final { white } else { white.gamma_multiply(0.75) });
            if !e.tgt_final {
                t = t.italics();
            }
            ui.label(t);
            ui.add_space(4.0);
        }
    }

    fn status_ui(&mut self, ui: &mut egui::Ui) {
        let c = self.caps.lock();
        let small = FontId::proportional(12.0);
        if let Some(err) = &c.error {
            ui.label(RichText::new(format!("⚠ {err}")).font(small.clone()).color(Color32::from_rgb(255, 120, 110)));
        }
        if let Some((label, frac)) = &c.progress {
            ui.horizontal(|ui| {
                if *frac > 0.0 {
                    ui.add(egui::ProgressBar::new(*frac).desired_width(160.0));
                } else {
                    ui.spinner();
                }
                ui.label(RichText::new(label).font(small.clone()).color(Color32::from_gray(200)));
            });
        } else if !c.status.is_empty() {
            let mut line = c.status.clone();
            if let Some(ms) = c.mt_ms {
                line.push_str(&format!("  ·  translation {ms} ms"));
            }
            ui.label(RichText::new(line).font(small).color(Color32::from_gray(120)));
        }
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let d = &mut self.draft;
        ui.heading("LiveCaption settings");
        ui.add_space(6.0);
        egui::ScrollArea::vertical().max_height(SETTINGS_SIZE.y - 110.0).show(ui, |ui| {
            egui::Grid::new("settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Audio source");
                ui.horizontal(|ui| {
                    let current = d.source.name.clone().unwrap_or_else(|| SourceInfo::system().name);
                    egui::ComboBox::from_id_salt("src").width(300.0).selected_text(current).show_ui(ui, |ui| {
                        for s in &self.sources {
                            let sel = SourceSel { id: s.id.clone(), name: s.id.as_ref().map(|_| s.name.clone()) };
                            let checked = d.source.id == sel.id;
                            if ui.selectable_label(checked, &s.name).clicked() {
                                d.source = sel;
                            }
                        }
                    });
                    if ui.button("Refresh").on_hover_text("Refresh the list of apps playing audio").clicked() {
                        self.sources = audio::list_sources();
                    }
                });
                ui.end_row();

                ui.label("Speech engine");
                egui::ComboBox::from_id_salt("asr").width(300.0).selected_text(d.asr_engine.label()).show_ui(ui, |ui| {
                    for e in AsrEngine::ALL {
                        ui.selectable_value(&mut d.asr_engine, e, e.label());
                    }
                });
                ui.end_row();

                ui.label("Spoken language");
                if d.asr_engine == AsrEngine::Nemotron {
                    let cur = config::NEMOTRON_LOCALES.iter().find(|(c, _)| *c == d.asr_language).map_or("Auto-detect", |(_, n)| n);
                    egui::ComboBox::from_id_salt("srclang").width(300.0).selected_text(cur).show_ui(ui, |ui| {
                        for (code, name) in config::NEMOTRON_LOCALES {
                            ui.selectable_value(&mut d.asr_language, code.to_string(), *name);
                        }
                    });
                } else {
                    ui.label(RichText::new("auto-detected by this engine").weak());
                }
                ui.end_row();
                if d.asr_engine == AsrEngine::Nemotron {
                    if let Some(sugg) = config::suggested_engine(&d.asr_language) {
                        ui.label("");
                        ui.label(RichText::new(format!("Tip: {} is more accurate for this language", sugg.label())).color(Color32::from_rgb(230, 190, 90)));
                        ui.end_row();
                    }
                }

                ui.label("Translate to");
                let (_, en, _) = config::target_lang(&d.target_lang);
                egui::ComboBox::from_id_salt("tgt").width(300.0).selected_text(en).show_ui(ui, |ui| {
                    for (code, name, _) in config::TARGET_LANGS {
                        ui.selectable_value(&mut d.target_lang, code.to_string(), *name);
                    }
                });
                ui.end_row();

                ui.label("Translation model");
                egui::ComboBox::from_id_salt("mt").width(300.0).selected_text(d.mt_model.label()).show_ui(ui, |ui| {
                    for m in MtModel::ALL {
                        ui.selectable_value(&mut d.mt_model, m, m.label());
                    }
                });
                ui.end_row();
                if d.mt_model == MtModel::StreamRevise && !matches!(d.target_lang.as_str(), "zh" | "en" | "ja") {
                    ui.label("");
                    ui.label(RichText::new("StreamRevise is only trained for Chinese/English/Japanese targets").color(Color32::from_rgb(230, 190, 90)));
                    ui.end_row();
                }

                ui.label("Use GPU");
                ui.checkbox(&mut d.use_gpu, "offload to GPU when available (Metal / Vulkan)");
                ui.end_row();

                ui.label("Live translation");
                ui.checkbox(&mut d.live_partials, "translate captions while they're being spoken");
                ui.end_row();

                ui.label("Context");
                ui.checkbox(&mut d.use_context, "give the translator the previous captions");
                ui.end_row();

                if d.asr_engine == AsrEngine::Nemotron {
                    ui.label("Speech lookahead");
                    egui::ComboBox::from_id_salt("att").selected_text(lookahead_label(d.att_right)).show_ui(ui, |ui| {
                        for v in [0, 3, 6, 13] {
                            ui.selectable_value(&mut d.att_right, v, lookahead_label(v));
                        }
                    });
                    ui.end_row();
                }

                ui.label("Pause that ends a caption");
                ui.add(egui::Slider::new(&mut d.pause_ms, 300..=1500).suffix(" ms"));
                ui.end_row();

                ui.label("Font size");
                ui.add(egui::Slider::new(&mut d.font_size, 14.0..=56.0));
                ui.end_row();

                ui.label("Background opacity");
                ui.add(egui::Slider::new(&mut d.opacity, 0.0..=1.0));
                ui.end_row();

                ui.label("Previous captions shown");
                ui.add(egui::Slider::new(&mut d.history, 0..=4));
                ui.end_row();

                ui.label("Show original text");
                ui.checkbox(&mut d.show_original, "");
                ui.end_row();

                let (a, m) = d.thread_split();
                ui.label("CPU threads");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut d.asr_threads).range(0..=32).prefix("speech "));
                    ui.add(egui::DragValue::new(&mut d.mt_threads).range(0..=32).prefix("translate "));
                    ui.label(RichText::new(format!("(0 = auto: {a} / {m})")).weak());
                });
                ui.end_row();
            });
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!("Models and llama-server are cached in {}", crate::models::cache_dir().display()))
                    .small()
                    .weak(),
            );
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("Apply").clicked() {
                self.close_settings(ctx, true);
            }
            if ui.button("Cancel").clicked() {
                self.close_settings(ctx, false);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Quit").clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
        });
    }
}

fn lookahead_label(v: i32) -> String {
    match v {
        0 => "0 ms (fastest, least accurate)".into(),
        3 => "240 ms (default)".into(),
        6 => "480 ms".into(),
        _ => "1040 ms (most accurate)".into(),
    }
}

/// Settings that only affect drawing don't need the pipeline restarted.
fn needs_restart(a: &Settings, b: &Settings) -> bool {
    let strip = |s: &Settings| {
        let mut s = s.clone();
        s.font_size = 0.0;
        s.opacity = 0.0;
        s.history = 0;
        s.show_original = false;
        serde_json::to_string(&s).unwrap_or_default()
    };
    strip(a) != strip(b)
}

impl eframe::App for Overlay {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0; 4]
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // Translations stream in token by token from another thread.
        ctx.request_repaint_after(Duration::from_millis(80));
        let alpha = if self.show_settings { 0.96 } else { self.settings.opacity };
        let bg = Color32::from_black_alpha((alpha * 255.0) as u8);
        let rect = ui.max_rect();
        let hovered = ctx.input(|i| i.pointer.hover_pos()).is_some_and(|p| rect.contains(p));

        egui::Frame::new()
            .fill(bg)
            .corner_radius(CornerRadius::same(10))
            .stroke(if hovered { Stroke::new(1.0, Color32::from_white_alpha(40)) } else { Stroke::NONE })
            .inner_margin(egui::Margin::symmetric(16, 10))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                // Background drag moves the window.
                let drag = ui.interact(ui.max_rect(), ui.scope_id().with("drag"), Sense::click_and_drag());
                if drag.drag_started() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }
                if self.show_settings {
                    self.settings_ui(ui, &ctx);
                    return;
                }
                if drag.double_clicked() {
                    self.open_settings(&ctx);
                }
                // Captions anchored to the bottom; status line under them.
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    self.status_ui(ui);
                    ui.with_layout(Layout::top_down(Align::Min), |ui| {
                        egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                            self.captions_ui(ui);
                        });
                    });
                });
            });

        if hovered && !self.show_settings {
            // Floating buttons in the top-right corner.
            let area = egui::Area::new(ui.scope_id().with("buttons")).fixed_pos(rect.right_top() + Vec2::new(-64.0, 6.0)).order(egui::Order::Foreground);
            area.show(&ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("⚙").on_hover_text("Settings (or double-click)").clicked() {
                        self.open_settings(&ctx);
                    }
                    if ui.small_button("✕").on_hover_text("Quit").clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
            });
            // Resize grip.
            let grip = egui::Rect::from_min_size(rect.right_bottom() - Vec2::splat(16.0), Vec2::splat(16.0));
            let r = ui.interact(grip, ui.scope_id().with("grip"), Sense::drag());
            if r.drag_started() {
                ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(egui::ResizeDirection::SouthEast));
            }
            ui.painter().text(grip.center(), egui::Align2::CENTER_CENTER, "◢", FontId::proportional(12.0), Color32::from_white_alpha(80));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.pipeline.take();
    }
}

/// Add system fonts covering CJK, Indic, Thai, Arabic, Hebrew etc. as
/// fallbacks behind egui's built-in fonts (which only cover Latin/Greek/
/// Cyrillic plus emoji).
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut added = Vec::new();
    for path in system_font_candidates() {
        if added.contains(&path) || !std::path::Path::new(&path).is_file() {
            continue;
        }
        match std::fs::read(&path) {
            Ok(bytes) => {
                let name = format!("sys{}", added.len());
                fonts.font_data.insert(name.clone(), Arc::new(egui::FontData::from_owned(bytes)));
                for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                    fonts.families.entry(fam).or_default().push(name.clone());
                }
                log::info!("font fallback: {path}");
                added.push(path);
            }
            Err(e) => log::warn!("font {path}: {e}"),
        }
    }
    ctx.set_fonts(fonts);
}

fn system_font_candidates() -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    #[cfg(windows)]
    {
        let dir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into()) + "\\Fonts\\";
        for f in ["segoeui.ttf", "msyh.ttc", "YuGothM.ttc", "meiryo.ttc", "malgun.ttf", "Nirmala.ttc", "Nirmala.ttf", "LeelawUI.ttf", "seguisym.ttf"] {
            v.push(format!("{dir}{f}"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        for f in [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/System/Library/Fonts/Thonburi.ttc",
            "/System/Library/Fonts/GeezaPro.ttc",
            "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        ] {
            v.push(f.into());
        }
    }
    #[cfg(target_os = "linux")]
    {
        // Ask fontconfig for a sans font per script, then common paths.
        for lang in ["en", "zh-cn", "ja", "ko", "ar", "he", "hi", "th", "bn", "ta"] {
            if let Ok(out) = std::process::Command::new("fc-match").args(["-f", "%{file}", &format!("sans:lang={lang}")]).output() {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() {
                    v.push(p);
                }
            }
        }
        for f in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        ] {
            v.push(f.into());
        }
    }
    v
}
