//! Gemini Web API 适配器 —— 将 Google Gemini 网页接口转换为 OpenAI 兼容格式
//!
//! 无需账号、无需 Cookie，直接调用 Gemini 公开的 StreamGenerate 端点。
//! 覆盖模型：gemini-3.5-flash, gemini-3.5-flash-thinking
//!
//! ## 数据流
//!
//! ChatCompletionsRequest → messages_to_prompt() → Gemini HTTP 请求
//!   → 流解析（extract_texts_from_line）→ ChatCompletionsResponseChunk 流

mod client;
mod response;
pub(crate) mod types;

use log::debug;

use crate::openai_adapter::types::{ChatCompletionsRequest, ChatCompletionsResponse, MessageContent};
use crate::openai_adapter::{ChatOutput, ChatResult, OpenAIAdapterError};

use types::{resolve_model, GeminiModelConfig};

/// Gemini 适配器
#[derive(Clone)]
pub(crate) struct GeminiAdapter {
    proxy_url: Option<String>,
    request_timeout_secs: u64,
}

impl GeminiAdapter {
    /// 创建 Gemini 适配器
    pub fn new(proxy_url: Option<String>) -> Self {
        Self {
            proxy_url,
            request_timeout_secs: 180,
        }
    }

    /// POST /v1/chat/completions
    pub async fn chat_completions(
        &self,
        req: ChatCompletionsRequest,
        request_id: &str,
    ) -> Result<ChatResult<ChatOutput>, OpenAIAdapterError> {
        debug!(
            target: "gemini_adapter",
            "req={} Gemini 适配器处理: model={}, stream={}",
            request_id, req.model, req.stream
        );

        let (cfg, resolved_model_name) = resolve_model(&req.model);
        let prompt = messages_to_prompt(&req.messages);

        if prompt.trim().is_empty() {
            return Err(OpenAIAdapterError::BadRequest("empty prompt".into()));
        }

        let proxy = self.proxy_url.as_deref();
        let timeout = self.request_timeout_secs;

        if req.stream {
            // 流式响应
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let prompt_clone = prompt.clone();
            let cfg_clone = GeminiModelConfig {
                name: cfg.name,
                mode: cfg.mode,
                think: cfg.think,
                description: cfg.description,
            };
            let proxy_clone = proxy.map(|s| s.to_string());

            tokio::task::spawn_blocking(move || {
                client::send_request_stream(
                    &prompt_clone,
                    &cfg_clone,
                    proxy_clone.as_deref(),
                    timeout,
                    tx,
                );
            });

            let stream = response::create_stream(rx, resolved_model_name.clone());
            let prompt_tokens = (prompt.len() / 4) as u32; // 粗略估计

            Ok(ChatResult {
                data: ChatOutput::Stream(stream),
                account_id: "gemini".to_string(),
                prompt_tokens,
            })
        } else {
            // 非流式
            let prompt_clone = prompt.clone();
            let cfg_clone = GeminiModelConfig {
                name: cfg.name,
                mode: cfg.mode,
                think: cfg.think,
                description: cfg.description,
            };
            let proxy_clone = proxy.map(|s| s.to_string());

            let text = tokio::task::spawn_blocking(move || {
                client::send_request(&prompt_clone, &cfg_clone, proxy_clone.as_deref(), timeout)
            })
            .await
            .map_err(|e| OpenAIAdapterError::Internal(format!("spawn_blocking: {}", e)))??;

            // 构造非流式响应
            let json = ChatCompletionsResponse {
                id: format!("chatcmpl-{:016x}", rand::random::<u64>()),
                object: "chat.completion",
                created: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                model: resolved_model_name,
                choices: vec![crate::openai_adapter::types::Choice {
                    index: 0,
                    message: crate::openai_adapter::types::MessageResponse {
                        role: "assistant",
                        content: if text.is_empty() { None } else { Some(text.clone()) },
                        reasoning_content: None,
                        refusal: None,
                        annotations: None,
                        audio: None,
                        function_call: None,
                        tool_calls: None,
                    },
                    finish_reason: Some("stop"),
                    logprobs: None,
                }],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            };

            let prompt_tokens = (prompt.len() / 4) as u32;
            let completion_tokens = (text.len() / 4) as u32;

            debug!(
                target: "gemini_adapter",
                "req={} Gemini 非流式响应: content_len={}, prompt_tokens={}, completion_tokens={}",
                request_id,
                text.len(),
                prompt_tokens,
                completion_tokens
            );

            Ok(ChatResult {
                data: ChatOutput::Json(json),
                account_id: "gemini".to_string(),
                prompt_tokens,
            })
        }
    }
}

/// 将 OpenAI messages 转换为 Gemini 文本 prompt
///
/// 格式：
/// - system → "[System instruction]: ..."
/// - user → 直接文本
/// - assistant → "[Assistant]: ..."
/// - tool → "[Tool result]: ..."
/// - tool_calls → 格式化为 tool_call 代码块
fn messages_to_prompt(messages: &[crate::openai_adapter::types::Message]) -> String {
    let mut parts: Vec<String> = Vec::new();

    for msg in messages {
        let role = &msg.role;
        let content = format_content(&msg.content);

        match role.as_str() {
            "system" => {
                parts.push(format!("[System instruction]: {}", content));
            }
            "assistant" => {
                let mut text = content;

                // 格式化 tool_calls
                if let Some(ref calls) = msg.tool_calls {
                    for tc in calls {
                        if let Some(ref func) = tc.function {
                            let args_str = &func.arguments;
                            text.push_str(&format!(
                                "\n```tool_call\n{{\"name\": \"{}\", \"arguments\": {}}}\n```",
                                func.name, args_str
                            ));
                        }
                    }
                }

                if !text.is_empty() {
                    parts.push(format!("[Assistant]: {}", text));
                }
            }
            "tool" => {
                parts.push(format!(
                    "[Tool result{}]: {}",
                    msg.name.as_deref().map(|n| format!(" for {}", n)).unwrap_or_default(),
                    content
                ));
            }
            _ => {
                // user 和其他角色：直接文本
                if !content.is_empty() {
                    parts.push(content);
                }
            }
        }
    }

    parts.join("\n\n")
}

/// 格式化消息内容为纯文本
fn format_content(content: &Option<MessageContent>) -> String {
    match content {
        Some(MessageContent::Text(t)) => t.clone(),
        Some(MessageContent::Parts(parts)) => {
            let mut texts = Vec::new();
            for part in parts {
                match part.ty.as_str() {
                    "text" => {
                        if let Some(ref t) = part.text {
                            texts.push(t.clone());
                        }
                    }
                    "image_url" | "image" => {
                        texts.push("[Image input]".to_string());
                    }
                    "input_audio" => {
                        texts.push("[Audio input]".to_string());
                    }
                    "file" => {
                        if let Some(ref file_data) = part.file {
                            if let Some(ref name) = file_data.filename {
                                texts.push(format!("[File: {}]", name));
                            } else {
                                texts.push("[File]".to_string());
                            }
                        } else {
                            texts.push("[File]".to_string());
                        }
                    }
                    other => {
                        texts.push(format!("[{} content]", other));
                    }
                }
            }
            texts.join("\n")
        }
        None => String::new(),
    }
}
