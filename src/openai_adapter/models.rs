//! OpenAI 模型列表响应生成
//!
//! 基于 DeepSeek model_types + model_aliases 静态生成 OpenAI /models 响应。

use crate::gemini_adapter::types::{self as gemini_types, GeminiModelConfig};
use crate::openai_adapter::types::{OpenAIModel, OpenAIModelList};

const MODEL_CREATED: u64 = 1_090_108_800;
const MODEL_OWNED_BY: &str = "deepseek-web (proxied by https://github.com/NIyueeE)";

/// 根据 model_types + aliases 生成模型列表
pub fn list(
    model_types: &[String],
    max_input_tokens: &[u32],
    max_output_tokens: &[u32],
    aliases: &[String],
) -> OpenAIModelList {
    let mut data: Vec<OpenAIModel> = model_types
        .iter()
        .enumerate()
        .map(|(idx, ty)| {
            let input = max_input_tokens.get(idx).copied();
            let output = max_output_tokens.get(idx).copied();
            make_model(&format!("deepseek-{}", ty), input, output)
        })
        .collect();

    // 添加别名模型（按 index 对齐 model_types）
    for (i, alias) in aliases.iter().enumerate() {
        if let Some(_ty) = model_types.get(i) {
            let input = max_input_tokens.get(i).copied();
            let output = max_output_tokens.get(i).copied();
            data.push(make_model(alias, input, output));
        }
    }

    // 添加 Gemini 免费模型
    for gm in gemini_types::GEMINI_MODELS {
        data.push(make_gemini_model(gm));
    }

    OpenAIModelList {
        object: "list",
        data,
    }
}

/// 查询单个模型
pub fn get(
    model_types: &[String],
    max_input_tokens: &[u32],
    max_output_tokens: &[u32],
    aliases: &[String],
    id: &str,
) -> Option<OpenAIModel> {
    let target = id.to_lowercase();

    // 先查 model_types
    if let Some((idx, ty)) = model_types
        .iter()
        .enumerate()
        .find(|(_, ty)| format!("deepseek-{}", ty).to_lowercase() == target)
    {
        let input = max_input_tokens.get(idx).copied();
        let output = max_output_tokens.get(idx).copied();
        return Some(make_model(&format!("deepseek-{}", ty), input, output));
    }

    // 再查 aliases（按 index 对齐 model_types）
    for (i, alias) in aliases.iter().enumerate() {
        if alias.to_lowercase() == target
            && let Some(_ty) = model_types.get(i)
        {
            let input = max_input_tokens.get(i).copied();
            let output = max_output_tokens.get(i).copied();
            return Some(make_model(&target, input, output));
        }
    }

    // 查 Gemini 模型
    if let Some(gm) = gemini_types::GEMINI_MODELS
        .iter()
        .find(|m| id.eq_ignore_ascii_case(m.name))
    {
        return Some(make_gemini_model(gm));
    }

    None
}

/// 构建 Gemini 模型对象
fn make_gemini_model(cfg: &GeminiModelConfig) -> OpenAIModel {
    OpenAIModel {
        id: cfg.name.to_string(),
        object: "model",
        created: 1_090_108_800,
        owned_by: "google",
        max_input_tokens: Some(1_000_000),
        max_output_tokens: Some(32_768),
        context_length: Some(1_000_000),
        context_window: Some(1_000_000),
        max_context_length: Some(1_000_000),
        max_tokens: Some(32_768),
        max_completion_tokens: Some(32_768),
    }
}

fn make_model(id: &str, input: Option<u32>, output: Option<u32>) -> OpenAIModel {
    OpenAIModel {
        id: id.to_string(),
        object: "model",
        created: MODEL_CREATED,
        owned_by: MODEL_OWNED_BY,
        max_input_tokens: input,
        max_output_tokens: output,
        context_length: input,
        context_window: input,
        max_context_length: input,
        max_tokens: output,
        max_completion_tokens: output,
    }
}
