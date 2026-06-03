//! Gemini Web API 适配器 —— 将 Google Gemini 网页接口转换为 OpenAI 兼容格式
//!
//! 无需账号、无需 Cookie，直接调用 Gemini 公开的 StreamGenerate 端点。
//! 覆盖模型：gemini-3.5-flash, gemini-3.5-flash-thinking
//!
//! 工具调用复用 `openai_adapter::request::tools`（注入工具定义）和
//! `openai_adapter::response::tool_parser`（解析响应中的 tool_calls）。

mod client;
pub(crate) mod types;

use log::debug;

use crate::openai_adapter::request::tools as request_tools;
use crate::openai_adapter::response::tool_parser::{self, TOOL_CALL_END, TOOL_CALL_START};
use crate::openai_adapter::types::{
    ChatCompletionsRequest, ChatCompletionsResponse, ChatCompletionsResponseChunk, ChunkChoice,
    Choice, Delta, MessageContent, MessageResponse, ToolCall,
};
use crate::openai_adapter::{ChatOutput, ChatResult, ChunkStream, OpenAIAdapterError};

use types::{resolve_model, GeminiModelConfig};

/// Gemini 适配器
#[derive(Clone)]
pub(crate) struct GeminiAdapter {
    proxy_url: Option<String>,
    request_timeout_secs: u64,
}

impl GeminiAdapter {
    pub fn new(proxy_url: Option<String>) -> Self {
        Self {
            proxy_url,
            request_timeout_secs: 180,
        }
    }

    /// POST /v1/chat/completions
    pub async fn chat_completions(
        &self,
        mut req: ChatCompletionsRequest,
        request_id: &str,
    ) -> Result<ChatResult<ChatOutput>, OpenAIAdapterError> {
        debug!(
            target: "gemini_adapter",
            "req={} Gemini 适配器处理: model={}, stream={}",
            request_id, req.model, req.stream
        );

        let (cfg, resolved_model_name) = resolve_model(&req.model);
        let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false)
            || req.functions.as_ref().map(|f| !f.is_empty()).unwrap_or(false);

        // 复用 tools.rs：提取工具定义
        let tool_ctx = if has_tools {
            // 兼容旧版 functions → tools
            if let Some(functions) = req.functions.clone()
                && !functions.is_empty()
            {
                req.tools = Some(
                    functions
                        .into_iter()
                        .map(|f| crate::openai_adapter::types::Tool {
                            ty: "function".to_string(),
                            function: Some(f),
                            custom: None,
                        })
                        .collect(),
                );
            }
            Some(
                request_tools::extract(&req)
                    .map_err(|e| OpenAIAdapterError::BadRequest(format!("tools: {}", e)))?,
            )
        } else {
            None
        };

        let prompt = messages_to_prompt(&req.messages, tool_ctx.as_ref());

        if prompt.trim().is_empty() {
            return Err(OpenAIAdapterError::BadRequest("empty prompt".into()));
        }

        let proxy = self.proxy_url.as_deref();
        let timeout = self.request_timeout_secs;

        let prompt_tokens = (prompt.len() / 4) as u32;

        if req.stream {
            self.do_stream(prompt, cfg, resolved_model_name, proxy, timeout, prompt_tokens)
                .await
        } else {
            self.do_non_stream(prompt, cfg, resolved_model_name, proxy, timeout, prompt_tokens)
                .await
        }
    }

    async fn do_stream(
        &self,
        prompt: String,
        cfg: &GeminiModelConfig,
        model_name: String,
        proxy: Option<&str>,
        timeout: u64,
        prompt_tokens: u32,
    ) -> Result<ChatResult<ChatOutput>, OpenAIAdapterError> {
        // 始终使用阻塞请求收齐全文，然后构造流：
        // 1. 解析 tool_calls（如有）
        // 2. 构造合成流（text → tool_calls → finish）
        let cfg_clone = GeminiModelConfig {
            name: cfg.name,
            mode: cfg.mode,
            think: cfg.think,
            description: cfg.description,
        };
        let proxy_clone = proxy.map(|s| s.to_string());

        let text = tokio::task::spawn_blocking(move || {
            client::send_request(&prompt, &cfg_clone, proxy_clone.as_deref(), timeout)
        })
        .await
        .map_err(|e| OpenAIAdapterError::Internal(format!("spawn_blocking: {}", e)))??;

        let (content, tool_calls) = parse_response_tools(&text);
        let finish_reason = if tool_calls.is_some() {
            "tool_calls"
        } else {
            "stop"
        };

        // 合成流：content chunk（如有）→ tool_calls chunk（如有）→ finish chunk
        use futures::stream;
        let id = format!("chatcmpl-{:016x}", rand::random::<u64>());
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let m = model_name.clone();

        let mut chunks: Vec<ChatCompletionsResponseChunk> = Vec::new();

        // 角色 chunk
        chunks.push(ChatCompletionsResponseChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: m.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant"),
                    ..Default::default()
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
            service_tier: None,
            system_fingerprint: None,
        });

        // 内容 chunk
        if let Some(ref c) = content
            && !c.is_empty()
        {
            chunks.push(ChatCompletionsResponseChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: m.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        content: Some(c.clone()),
                        ..Default::default()
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            });
        }

        // tool_calls chunk
        if let Some(ref calls) = tool_calls {
            chunks.push(ChatCompletionsResponseChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: m.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        tool_calls: Some(calls.clone()),
                        ..Default::default()
                    },
                    finish_reason: Some(finish_reason),
                    logprobs: None,
                }],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            });
        }

        // finish chunk（若无 tool_calls）
        if tool_calls.is_none() {
            chunks.push(ChatCompletionsResponseChunk {
                id,
                object: "chat.completion.chunk",
                created,
                model: m,
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: Delta::default(),
                    finish_reason: Some(finish_reason),
                    logprobs: None,
                }],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            });
        }

        let data: ChunkStream = Box::pin(stream::iter(chunks.into_iter().map(Ok)));

        Ok(ChatResult {
            data: ChatOutput::Stream(data),
            account_id: "gemini".to_string(),
            prompt_tokens,
        })
    }

    async fn do_non_stream(
        &self,
        prompt: String,
        cfg: &GeminiModelConfig,
        model_name: String,
        proxy: Option<&str>,
        timeout: u64,
        prompt_tokens: u32,
    ) -> Result<ChatResult<ChatOutput>, OpenAIAdapterError> {
        let cfg_clone = GeminiModelConfig {
            name: cfg.name,
            mode: cfg.mode,
            think: cfg.think,
            description: cfg.description,
        };
        let proxy_clone = proxy.map(|s| s.to_string());

        let text = tokio::task::spawn_blocking(move || {
            client::send_request(&prompt, &cfg_clone, proxy_clone.as_deref(), timeout)
        })
        .await
        .map_err(|e| OpenAIAdapterError::Internal(format!("spawn_blocking: {}", e)))??;

        // 复用 tool_parser.rs：从响应文本解析 tool_calls
        let (content, tool_calls) = parse_response_tools(&text);

        let finish_reason = if tool_calls.is_some() {
            "tool_calls"
        } else {
            "stop"
        };

        let json = ChatCompletionsResponse {
            id: format!("chatcmpl-{:016x}", rand::random::<u64>()),
            object: "chat.completion",
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model: model_name,
            choices: vec![Choice {
                index: 0,
                message: MessageResponse {
                    role: "assistant",
                    content: content.clone(),
                    reasoning_content: None,
                    refusal: None,
                    annotations: None,
                    audio: None,
                    function_call: None,
                    tool_calls,
                },
                finish_reason: Some(finish_reason),
                logprobs: None,
            }],
            usage: None,
            service_tier: None,
            system_fingerprint: None,
        };

        let completion_tokens = (text.len() / 4) as u32;
        debug!(
            target: "gemini_adapter",
            "非流式响应: content_len={}, tool_calls={}, prompt_tokens={}, completion_tokens={}",
            content.as_ref().map(|c| c.len()).unwrap_or(0),
            json.choices[0].message.tool_calls.is_some(),
            prompt_tokens,
            completion_tokens,
        );

        Ok(ChatResult {
            data: ChatOutput::Json(json),
            account_id: "gemini".to_string(),
            prompt_tokens,
        })
    }
}

/// 从响应文本中解析 tool_calls，分离出纯文本内容和工具调用
fn parse_response_tools(text: &str) -> (Option<String>, Option<Vec<ToolCall>>) {
    // 使用 tag_config 默认值（包含 TOOL_CALL_START/TOOL_CALL_END）
    let tag_config = tool_parser::TagConfig::from_config(
        &crate::config::ToolCallTagConfig::default(),
    );

    match tool_parser::parse_tool_calls_with(text, &tag_config) {
        Some((calls, remaining)) if !calls.is_empty() => {
            let content = if remaining.trim().is_empty() {
                None
            } else {
                Some(remaining.trim().to_string())
            };
            (content, Some(calls))
        }
        _ => {
            let trimmed = text.trim();
            let content = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
            (content, None)
        }
    }
}

/// 将 OpenAI messages 转换为 Gemini 文本 prompt
///
/// 当提供 ToolContext 时，在 prompt 末尾注入工具定义和格式说明。
fn messages_to_prompt(
    messages: &[crate::openai_adapter::types::Message],
    tool_ctx: Option<&request_tools::ToolContext>,
) -> String {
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

                // 格式化历史 tool_calls
                if let Some(ref calls) = msg.tool_calls {
                    for tc in calls {
                        if let Some(ref func) = tc.function {
                            text.push_str(&format!(
                                "\n{TOOL_CALL_START}[{{\"name\": \"{}\", \"arguments\": {}}}]{TOOL_CALL_END}",
                                func.name, func.arguments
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
                    msg.name.as_deref()
                        .map(|n| format!(" for {}", n))
                        .unwrap_or_default(),
                    content
                ));
            }
            _ => {
                if !content.is_empty() {
                    parts.push(content);
                }
            }
        }
    }

    // 注入工具定义（复用 tools.rs 的输出）
    if let Some(ctx) = tool_ctx {
        let mut tool_parts = Vec::new();

        if let Some(ref format) = ctx.format_block {
            tool_parts.push(format.clone());
        }
        if let Some(ref defs) = ctx.defs_text {
            tool_parts.push(defs.clone());
        }
        if let Some(ref inst) = ctx.instruction_text {
            tool_parts.push(inst.clone());
        }

        if !tool_parts.is_empty() {
            parts.push(format!(
                "[System instruction]:\n{}",
                tool_parts.join("\n\n")
            ));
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
