//! The overlay: a borderless, translucent, always-on-top window showing the
//! last few captions (original + translation), with an in-window settings
//! panel. Drag anywhere to move; hover for the Settings / × buttons.
//!
//! Layout: the newest caption lives in a fixed slot at the bottom, sized for
//! a full-length caption and anchored at its top, so it neither moves nor
//! pushes anything while it grows; finished captions stack upward above it.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use eframe::egui::text::{LayoutJob, TextFormat};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontFamily, FontId, Galley, Layout, Painter, Pos2, Rect, RichText, Sense, Stroke, UiBuilder, Vec2,
};

use crate::audio::{self, SourceInfo};
use crate::captions::{Captions, Entry, Notify, Shared};
use crate::config::{self, AsrEngine, MtModel, Settings, SourceSel};
use crate::pipeline::{Input, Pipeline};

const CAPTION_SIZE: Vec2 = Vec2::new(960.0, 320.0);
const SETTINGS_SIZE: Vec2 = Vec2::new(660.0, 560.0);
const STATUS_H: f32 = 16.0;
const CAPTION_FAMILY: &str = "caption";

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
            let mut fonts = Fonts::default();
            fonts.apply(&cc.egui_ctx, &settings.caption_font);
            Ok(Box::new(Overlay::new(cc.egui_ctx.clone(), settings, wav, fonts)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Audio,
    Translation,
    Captions,
    Appearance,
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
    tab: Tab,
    sources: Vec<SourceInfo>,
    fonts: Fonts,
    font_filter: String,
    /// Caption window size to restore when the settings panel closes.
    caption_size: Vec2,
    #[cfg(target_os = "macos")]
    mac_window_setup: bool,
}

impl Overlay {
    fn new(ctx: egui::Context, settings: Settings, wav: Option<PathBuf>, fonts: Fonts) -> Overlay {
        let caps = Captions::new(settings.history);
        let mut o = Overlay {
            ctx,
            draft: settings.clone(),
            settings,
            caps,
            pipeline: None,
            wav,
            show_settings: false,
            tab: Tab::Audio,
            sources: vec![],
            fonts,
            font_filter: String::new(),
            caption_size: CAPTION_SIZE,
            #[cfg(target_os = "macos")]
            mac_window_setup: false,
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
        if let Some(r) = ctx.input(|i| i.viewport().inner_rect) {
            self.caption_size = r.size();
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(SETTINGS_SIZE));
    }

    fn close_settings(&mut self, ctx: &egui::Context, apply: bool) {
        self.show_settings = false;
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(self.caption_size));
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
        // Back to the applied font if a different one was being previewed.
        self.fonts.apply(ctx, &self.settings.caption_font);
    }

    fn status_ui(&mut self, ui: &mut egui::Ui) {
        let c = self.caps.lock();
        let small = FontId::proportional(12.0);
        if let Some(err) = &c.error {
            ui.label(RichText::new(format!("⚠ {err}")).font(small).color(Color32::from_rgb(255, 120, 110)));
        } else if let Some((label, frac)) = &c.progress {
            ui.horizontal(|ui| {
                if *frac > 0.0 {
                    ui.add(egui::ProgressBar::new(*frac).desired_width(160.0).desired_height(12.0));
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
        ui.horizontal(|ui| {
            ui.heading("LiveCaption settings");
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            for (t, name) in [(Tab::Audio, "Audio & speech"), (Tab::Translation, "Translation"), (Tab::Captions, "Captions"), (Tab::Appearance, "Appearance")]
            {
                ui.selectable_value(&mut self.tab, t, name);
            }
        });
        ui.separator();
        egui::ScrollArea::vertical().max_height(SETTINGS_SIZE.y - 120.0).auto_shrink([false, false]).show(ui, |ui| match self.tab {
            Tab::Audio => self.audio_tab(ui),
            Tab::Translation => self.translation_tab(ui),
            Tab::Captions => self.captions_tab(ui),
            Tab::Appearance => self.appearance_tab(ui, ctx),
        });
        ui.separator();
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

    fn audio_tab(&mut self, ui: &mut egui::Ui) {
        let d = &mut self.draft;
        egui::Grid::new("audio").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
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

            ui.label("Use GPU");
            ui.checkbox(&mut d.use_gpu, "offload to GPU when available (Metal / Vulkan)");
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
        ui.label(RichText::new(format!("Models and llama-server are cached in {}", crate::models::cache_dir().display())).small().weak());
        ui.label(RichText::new(format!("Log: {}", crate::log_path().display())).small().weak());
    }

    fn translation_tab(&mut self, ui: &mut egui::Ui) {
        let d = &mut self.draft;
        egui::Grid::new("mt").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Translate to");
            let (_, en, _) = config::target_lang(&d.target_lang);
            egui::ComboBox::from_id_salt("tgt").width(300.0).selected_text(en).show_ui(ui, |ui| {
                for (code, name, _) in config::TARGET_LANGS {
                    ui.selectable_value(&mut d.target_lang, code.to_string(), *name);
                }
            });
            ui.end_row();

            ui.label("Translation model");
            egui::ComboBox::from_id_salt("mtm").width(300.0).selected_text(d.mt_model.label()).show_ui(ui, |ui| {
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

            ui.label("Live translation");
            ui.checkbox(&mut d.live_partials, "translate captions while they're being spoken");
            ui.end_row();

            ui.label("Context");
            ui.checkbox(&mut d.use_context, "give the translator the previous captions");
            ui.end_row();
        });
    }

    fn captions_tab(&mut self, ui: &mut egui::Ui) {
        let d = &mut self.draft;
        egui::Grid::new("caps").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Split at sentence ends");
            ui.label(RichText::new(". ! ? 。！？ always start a new caption").weak());
            ui.end_row();

            ui.label("Split long sentences");
            ui.checkbox(&mut d.split_clauses, "also at commas, semicolons and colons");
            ui.end_row();

            ui.label("Longest caption");
            ui.add(egui::Slider::new(&mut d.max_caption_chars, 40..=200).suffix(" characters"));
            ui.end_row();

            ui.label("Previous captions shown");
            ui.add(egui::Slider::new(&mut d.history, 0..=4));
            ui.end_row();

            ui.label("Show original text");
            ui.checkbox(&mut d.show_original, "above the translation");
            ui.end_row();
        });
        ui.add_space(6.0);
        ui.label(
            RichText::new("Shorter captions are easier to read but give the translator less of the sentence at once. Chinese/Japanese/Korean captions are cut at 40% of the length.")
                .small()
                .weak(),
        );
    }

    fn appearance_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let before = self.draft.caption_font.clone();
        let d = &mut self.draft;
        egui::Grid::new("look").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Font");
            let label = if d.caption_font.is_empty() { "Default".to_string() } else { d.caption_font.clone() };
            egui::ComboBox::from_id_salt("font").width(300.0).height(320.0).selected_text(label).show_ui(ui, |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.font_filter).hint_text("search…").desired_width(280.0));
                ui.selectable_value(&mut d.caption_font, String::new(), "Default");
                let filter = self.font_filter.to_lowercase();
                for fam in self.fonts.families() {
                    if filter.is_empty() || fam.to_lowercase().contains(&filter) {
                        ui.selectable_value(&mut d.caption_font, fam.clone(), fam);
                    }
                }
            });
            ui.end_row();

            ui.label("Translation size");
            ui.add(egui::Slider::new(&mut d.font_size, 14.0..=64.0));
            ui.end_row();

            ui.label("Original size");
            ui.add(egui::Slider::new(&mut d.orig_font_size, 10.0..=40.0));
            ui.end_row();

            ui.label("Translation color");
            egui::widgets::color_picker::color_edit_button_srgb(ui, &mut d.text_color);
            ui.end_row();

            ui.label("Original color");
            egui::widgets::color_picker::color_edit_button_srgb(ui, &mut d.orig_color);
            ui.end_row();

            ui.label("Background color");
            egui::widgets::color_picker::color_edit_button_srgb(ui, &mut d.bg_color);
            ui.end_row();

            ui.label("Background opacity");
            ui.add(egui::Slider::new(&mut d.opacity, 0.0..=1.0));
            ui.end_row();

            ui.label("Text shadow");
            ui.checkbox(&mut d.text_shadow, "helps on a clear background");
            ui.end_row();
        });
        if self.draft.caption_font != before {
            self.fonts.apply(ctx, &self.draft.caption_font);
        }

        // Preview with the draft style.
        ui.add_space(10.0);
        ui.label(RichText::new("Preview").weak());
        let d = &self.draft;
        let h = d.orig_font_size * 1.4 + d.font_size * 1.35 * 2.0 + 20.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(8), bg_color(d, d.opacity));
        let inner = rect.shrink2(Vec2::new(14.0, 10.0));
        let style = Style::from(d);
        let sample = Entry {
            id: 0,
            src: "So you have to trust that the dots will somehow connect in your future.".into(),
            src_final: true,
            tgt: "Also muss man darauf vertrauen, dass sich die Punkte in der Zukunft irgendwie verbinden.".into(),
            tgt_final: true,
            tgt_streaming: false,
        };
        let laid = style.lay(&painter, &sample, inner.width(), 1.0);
        style.paint(&painter, &laid, inner.left_top());
    }
}

/// Caption styling resolved from settings.
struct Style {
    big: FontId,
    small: FontId,
    text: Color32,
    orig: Color32,
    shadow: bool,
    show_original: bool,
}

impl From<&Settings> for Style {
    fn from(s: &Settings) -> Style {
        let fam = FontFamily::Name(CAPTION_FAMILY.into());
        Style {
            big: FontId::new(s.font_size, fam.clone()),
            small: FontId::new(s.orig_font_size, fam),
            text: rgb(s.text_color),
            orig: rgb(s.orig_color),
            shadow: s.text_shadow,
            show_original: s.show_original,
        }
    }
}

struct Laid {
    src: Option<Arc<Galley>>,
    tgt: Arc<Galley>,
    height: f32,
}

const SRC_GAP: f32 = 2.0;

impl Style {
    fn galley(&self, painter: &Painter, text: &str, font: &FontId, color: Color32, italics: bool, width: f32) -> Arc<Galley> {
        let mut job = LayoutJob::single_section(text.to_owned(), TextFormat { font_id: font.clone(), color, italics, ..Default::default() });
        job.wrap.max_width = width;
        painter.layout_job(job)
    }

    fn lay(&self, painter: &Painter, e: &Entry, width: f32, fade: f32) -> Laid {
        let src = (self.show_original && !e.src.is_empty())
            .then(|| self.galley(painter, &e.src, &self.small, self.orig.gamma_multiply(fade), !e.src_final, width));
        let tgt_text = if e.tgt.is_empty() && !e.src.is_empty() { "…" } else { e.tgt.as_str() };
        let tgt_color = if e.tgt_final { self.text } else { self.text.gamma_multiply(0.8) };
        let tgt = self.galley(painter, tgt_text, &self.big, tgt_color.gamma_multiply(fade), !e.tgt_final, width);
        let height = src.as_ref().map_or(0.0, |g| g.size().y + SRC_GAP) + tgt.size().y;
        Laid { src, tgt, height }
    }

    fn paint(&self, painter: &Painter, l: &Laid, top_left: Pos2) {
        let mut pos = top_left;
        let draw = |g: &Arc<Galley>, pos: Pos2| {
            if self.shadow {
                let a = (g.job.sections.first().map_or(255, |s| s.format.color.a()) as f32 * 0.8) as u8;
                painter.galley_with_override_text_color(pos + Vec2::splat(1.5), g.clone(), Color32::from_black_alpha(a));
            }
            painter.galley(pos, g.clone(), self.text);
        };
        if let Some(g) = &l.src {
            draw(g, pos);
            pos.y += g.size().y + SRC_GAP;
        }
        draw(&l.tgt, pos);
    }

    /// Height reserved for the live caption: a full-length caption's worth
    /// of lines, so growing text never moves.
    fn live_slot(&self, painter: &Painter, s: &Settings, width: f32) -> f32 {
        let row = |f: &FontId| painter.layout_no_wrap("Ag".into(), f.clone(), Color32::WHITE).size().y;
        let cjk_target = matches!(s.target_lang.as_str(), "zh" | "zh-Hant" | "ja" | "ko" | "yue");
        // Translations run ~25% longer than the source in Latin scripts and
        // ~half as many (double-width) characters in CJK.
        let (chars, char_w) =
            if cjk_target { (s.max_caption_chars as f32 * 0.45, s.font_size) } else { (s.max_caption_chars as f32 * 1.25, s.font_size * 0.5) };
        let tgt_lines = (chars * char_w / width).ceil().clamp(1.0, 4.0);
        let mut h = tgt_lines * row(&self.big);
        if self.show_original {
            let src_lines = (s.max_caption_chars as f32 * s.orig_font_size * 0.5 / width).ceil().clamp(1.0, 3.0);
            h += src_lines * row(&self.small) + SRC_GAP;
        }
        h
    }
}

impl Overlay {
    fn draw_captions(&self, ui: &egui::Ui, rect: Rect) {
        let s = &self.settings;
        let style = Style::from(s);
        let painter = ui.painter_at(rect);
        let c = self.caps.lock();
        let width = rect.width();
        let slot = style.live_slot(&painter, s, width);
        let Some(live) = c.entries.back() else {
            if c.progress.is_none() && c.error.is_none() {
                let g = style.galley(&painter, "Listening…", &style.small, Color32::from_gray(150), false, width);
                painter.galley(Pos2::new(rect.left(), rect.bottom() - slot), g, Color32::GRAY);
            }
            return;
        };
        let laid = style.lay(&painter, live, width, 1.0);
        let top = rect.bottom() - slot.max(laid.height);
        style.paint(&painter, &laid, Pos2::new(rect.left(), top));

        let gap = s.font_size * 0.4;
        let mut y = top - gap;
        for (age, e) in c.entries.iter().rev().skip(1).enumerate() {
            if y < rect.top() {
                break;
            }
            let fade = (0.8 - 0.2 * age as f32).max(0.35);
            let l = style.lay(&painter, e, width, fade);
            y -= l.height;
            style.paint(&painter, &l, Pos2::new(rect.left(), y));
            y -= gap;
        }
    }
}

fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

fn bg_color(s: &Settings, alpha: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(s.bg_color[0], s.bg_color[1], s.bg_color[2], (alpha.clamp(0.0, 1.0) * 255.0) as u8)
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
        let d = Settings::default();
        s.font_size = d.font_size;
        s.orig_font_size = d.orig_font_size;
        s.opacity = d.opacity;
        s.history = d.history;
        s.show_original = d.show_original;
        s.caption_font = d.caption_font;
        s.text_color = d.text_color;
        s.orig_color = d.orig_color;
        s.bg_color = d.bg_color;
        s.text_shadow = d.text_shadow;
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
        #[cfg(target_os = "macos")]
        if !self.mac_window_setup {
            self.mac_window_setup = true;
            mac::float_over_fullscreen_apps(_frame);
        }
        // Translations stream in token by token from another thread.
        ctx.request_repaint_after(Duration::from_millis(80));
        let bg = if self.show_settings { Color32::from_black_alpha(245) } else { bg_color(&self.settings, self.settings.opacity) };
        let rect = ui.max_rect();
        let hovered = ctx.input(|i| i.pointer.hover_pos()).is_some_and(|p| rect.contains(p));

        egui::Frame::new()
            .fill(bg)
            .corner_radius(CornerRadius::same(10))
            .stroke(if hovered { Stroke::new(1.0, Color32::from_white_alpha(40)) } else { Stroke::NONE })
            .inner_margin(egui::Margin::symmetric(16, 10))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                let full = ui.max_rect();
                // Background drag moves the window.
                let drag = ui.interact(full, ui.scope_id().with("drag"), Sense::click_and_drag());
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
                let caption_rect = Rect::from_min_max(full.min, Pos2::new(full.max.x, full.max.y - STATUS_H - 4.0));
                self.draw_captions(ui, caption_rect);
                let status_rect = Rect::from_min_max(Pos2::new(full.min.x, full.max.y - STATUS_H), full.max);
                ui.scope_builder(UiBuilder::new().max_rect(status_rect), |ui| self.status_ui(ui));
            });

        if hovered && !self.show_settings {
            // Floating buttons in the top-right corner.
            let area = egui::Area::new(ui.scope_id().with("buttons")).fixed_pos(rect.right_top() + Vec2::new(-104.0, 6.0)).order(egui::Order::Foreground);
            area.show(&ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("Settings").on_hover_text("Settings (or double-click)").clicked() {
                        self.open_settings(&ctx);
                    }
                    if ui.small_button(" × ").on_hover_text("Quit").clicked() {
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
        log::info!("window closed");
        self.pipeline.take();
    }
}

/// Fonts: egui's built-in fonts, then system fallbacks for scripts they
/// don't cover (CJK, Indic, Thai, Arabic, Hebrew...), plus an optional
/// user-chosen caption font in front of them all for captions.
#[derive(Default)]
struct Fonts {
    /// System font database, scanned on first need (takes a moment).
    db: Option<fontdb::Database>,
    families: Vec<String>,
    /// Fallback font files, read once.
    fallbacks: Option<Vec<(String, Arc<egui::FontData>)>>,
    applied: Option<String>,
}

impl Fonts {
    fn db(&mut self) -> &fontdb::Database {
        self.db.get_or_insert_with(|| {
            let t = std::time::Instant::now();
            let mut db = fontdb::Database::new();
            db.load_system_fonts();
            let mut fams: Vec<String> = db.faces().filter_map(|f| f.families.first().map(|(n, _)| n.clone())).collect();
            fams.sort_by_key(|f| f.to_lowercase());
            fams.dedup();
            self.families = fams;
            log::info!("{} font families found in {:?}", self.families.len(), t.elapsed());
            db
        })
    }

    fn families(&mut self) -> Vec<String> {
        self.db();
        self.families.clone()
    }

    fn load_family(&mut self, family: &str) -> Option<egui::FontData> {
        let db = self.db();
        let q = fontdb::Query { families: &[fontdb::Family::Name(family)], ..Default::default() };
        let id = db.query(&q)?;
        db.with_face_data(id, |data, index| {
            let mut fd = egui::FontData::from_owned(data.to_vec());
            fd.index = index;
            fd
        })
    }

    /// Install fonts with `caption_font` ("" = default) for captions.
    fn apply(&mut self, ctx: &egui::Context, caption_font: &str) {
        if self.applied.as_deref() == Some(caption_font) {
            return;
        }
        let mut defs = egui::FontDefinitions::default();
        for (name, data) in self.fallbacks.get_or_insert_with(load_fallbacks).iter() {
            defs.font_data.insert(name.clone(), data.clone());
            for fam in [FontFamily::Proportional, FontFamily::Monospace] {
                defs.families.entry(fam).or_default().push(name.clone());
            }
        }
        let mut caption = defs.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
        if !caption_font.is_empty() {
            match self.load_family(caption_font) {
                Some(fd) => {
                    defs.font_data.insert("user-caption".into(), Arc::new(fd));
                    caption.insert(0, "user-caption".into());
                }
                None => log::warn!("font family {caption_font:?} not found"),
            }
        }
        defs.families.insert(FontFamily::Name(CAPTION_FAMILY.into()), caption);
        ctx.set_fonts(defs);
        self.applied = Some(caption_font.to_string());
    }
}

fn load_fallbacks() -> Vec<(String, Arc<egui::FontData>)> {
    let mut out: Vec<(String, Arc<egui::FontData>)> = Vec::new();
    let mut seen = Vec::new();
    for path in system_font_candidates() {
        if seen.contains(&path) || !std::path::Path::new(&path).is_file() {
            continue;
        }
        match std::fs::read(&path) {
            Ok(bytes) => {
                log::info!("font fallback: {path}");
                out.push((format!("sys{}", out.len()), Arc::new(egui::FontData::from_owned(bytes))));
                seen.push(path);
            }
            Err(e) => log::warn!("font {path}: {e}"),
        }
    }
    out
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

#[cfg(target_os = "macos")]
mod mac {
    use objc2_app_kit::{NSView, NSWindowCollectionBehavior};
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    /// Keep the overlay visible over full-screen apps (a full-screen video
    /// lives in its own Space, where an ordinary always-on-top window is not
    /// shown) and on every desktop.
    pub fn float_over_fullscreen_apps(window: &impl HasWindowHandle) {
        let Ok(handle) = window.window_handle() else { return };
        let RawWindowHandle::AppKit(h) = handle.as_raw() else { return };
        let view: &NSView = unsafe { h.ns_view.cast().as_ref() };
        let Some(window) = view.window() else { return };
        window.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces | NSWindowCollectionBehavior::FullScreenAuxiliary | NSWindowCollectionBehavior::Stationary,
        );
        // Above normal floating windows (NSStatusWindowLevel).
        window.setLevel(25);
        log::info!("overlay set to show on all Spaces, over full-screen apps");
    }
}
