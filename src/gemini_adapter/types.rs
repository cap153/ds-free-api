//! Gemini 模型定义 —— MODE_CATEGORY 枚举值映射
//!
//! 源自 Gemini 前端 JS（028-6eb337387583.js）：
//!   1=FAST, 2=THINKING

/// Gemini 模型配置
#[derive(Clone)]
pub(crate) struct GeminiModelConfig {
    pub name: &'static str,
    /// MODE_CATEGORY（inner[79]）：1=FAST, 2=THINKING
    pub mode: u32,
    /// Thinking mode（inner[17]）：0=thinking on, 4=off
    pub think: u32,
    pub description: &'static str,
}

/// 内置 Gemini 模型列表
pub(crate) const GEMINI_MODELS: &[GeminiModelConfig] = &[
    GeminiModelConfig {
        name: "gemini-3.5-flash",
        mode: 1,
        think: 4,
        description: "Fast general-purpose model",
    },
    GeminiModelConfig {
        name: "gemini-3.5-flash-thinking",
        mode: 2,
        think: 0,
        description: "Deep thinking mode, longest output (~20k chars)",
    },
];

/// 判断是否为已知 Gemini 模型
pub(crate) fn is_gemini_model(name: &str) -> bool {
    // 支持 "gemini-" 前缀匹配和精确匹配
    if name.starts_with("gemini-") {
        return true;
    }
    GEMINI_MODELS
        .iter()
        .any(|m| name.eq_ignore_ascii_case(m.name))
}

/// 查找模型配置，匹配失败时回退到 gemini-3.5-flash
pub(crate) fn resolve_model(name: &str) -> (&'static GeminiModelConfig, String) {
    GEMINI_MODELS
        .iter()
        .find(|m| name.eq_ignore_ascii_case(m.name))
        .map_or_else(
            || {
                log::warn!(
                    target: "gemini_adapter",
                    "未知 Gemini 模型 '{}'，回退到 gemini-3.5-flash",
                    name
                );
                (&GEMINI_MODELS[0], GEMINI_MODELS[0].name.to_string())
            },
            |cfg| (cfg, cfg.name.to_string()),
        )
}
