//! Hy-MT3 prompt construction (raw, so llama-server's prompt cache can reuse
//! the shared prefix across updates of the same caption).

const BOS_USER: &str = "<｜hy_begin▁of▁sentence｜><｜hy_User｜>";
const ASSISTANT: &str = "<｜hy_Assistant｜>";

fn wrap(p: &str) -> String {
    format!("{BOS_USER}{p}{ASSISTANT}")
}

/// Official default template (English instruction, English language name).
pub fn plain(target_en: &str, src: &str) -> String {
    wrap(&format!(
        "Translate the following text into {target_en}. Note that you should only output the translated result without any additional explanation:\n\n{src}"
    ))
}

/// Official "background information" template, with the previous captions
/// as background. The Chinese-instruction form is used because the English
/// one occasionally made the model translate the background instead of the
/// source. Static parts and context come first (cache-friendly).
pub fn with_context(target_en: &str, target_zh: &str, context: &[String], src: &str) -> String {
    if context.is_empty() {
        return plain(target_en, src);
    }
    wrap(&format!(
        "【背景信息】\n{}\n\n请结合背景信息将以下文本翻译为{target_zh}，注意只需要输出翻译后的结果，不要额外解释。\n\n【待翻译文本】\n{src}",
        context.join("\n")
    ))
}

/// StreamRevise fine-tune layout (Chinese instructions, Chinese language
/// names). `prev` = previous translation of this caption, if any.
pub fn stream_revise(target_zh: &str, context: &[String], prev: Option<&str>, is_final: bool, src: &str) -> String {
    let mut p = String::from(
        "【背景信息】\n这是实时语音字幕翻译：结合上下文与上一版译文，尽量沿用仍然正确的前缀；进行中可输出半句且不猜后文，本句结束时补全结尾。\n\n",
    );
    if !context.is_empty() {
        p.push_str("前文上下文：\n");
        for c in context {
            p.push_str(c);
            p.push('\n');
        }
        p.push('\n');
    }
    if let Some(prev) = prev.filter(|s| !s.is_empty()) {
        p.push_str("上一版译文：\n");
        p.push_str(prev);
        p.push_str("\n\n");
    }
    p.push_str(&format!(
        "状态：{}\n\n请结合背景信息将以下文本翻译为{target_zh}，注意只需要输出翻译后的结果，不要额外解释。\n\n【待翻译文本】\n{src}",
        if is_final { "本句结束" } else { "进行中" }
    ));
    wrap(&p)
}
