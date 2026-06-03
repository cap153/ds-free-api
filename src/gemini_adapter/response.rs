//! Gemini 响应转换 —— 将 Gemini 流/非流响应映射为 OpenAI 格式
//!
//! 负责 Gemini 增量文本 → ChatCompletionsResponseChunk / ChatCompletionsResponse 转换。

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::Stream;
use pin_project_lite::pin_project;
use tokio::sync::mpsc;

use crate::openai_adapter::types::{ChatCompletionsResponseChunk, ChunkChoice, Delta};
use crate::openai_adapter::{OpenAIAdapterError, ChunkStream};

static CHATCMPL_ID_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_chatcmpl_id() -> String {
    let n = CHATCMPL_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("chatcmpl-{:016x}", n)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pin_project! {
    /// Gemini 增量文本 → ChatCompletionsResponseChunk 流
    pub(crate) struct GeminiChunkStream {
        #[pin]
        rx: mpsc::UnboundedReceiver<Result<String, OpenAIAdapterError>>,
        model: String,
        id: String,
        finished: bool,
    }
}

impl GeminiChunkStream {
    pub(crate) fn new(
        rx: mpsc::UnboundedReceiver<Result<String, OpenAIAdapterError>>,
        model: String,
    ) -> Self {
        Self {
            rx,
            model,
            id: next_chatcmpl_id(),
            finished: false,
        }
    }
}

impl Stream for GeminiChunkStream {
    type Item = Result<ChatCompletionsResponseChunk, OpenAIAdapterError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();

        if *this.finished {
            return Poll::Ready(None);
        }

        match this.rx.poll_recv(cx) {
            Poll::Ready(Some(Ok(text))) => {
                let chunk = ChatCompletionsResponseChunk {
                    id: this.id.clone(),
                    object: "chat.completion.chunk",
                    created: now_secs(),
                    model: this.model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta {
                            content: Some(text),
                            ..Default::default()
                        },
                        finish_reason: None,
                        logprobs: None,
                    }],
                    usage: None,
                    service_tier: None,
                    system_fingerprint: None,
                };
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                *this.finished = true;
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                // 流正常结束，发送 finish chunk
                *this.finished = true;
                let chunk = ChatCompletionsResponseChunk {
                    id: this.id.clone(),
                    object: "chat.completion.chunk",
                    created: now_secs(),
                    model: this.model.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Delta::default(),
                        finish_reason: Some("stop"),
                        logprobs: None,
                    }],
                    usage: None,
                    service_tier: None,
                    system_fingerprint: None,
                };
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// 创建 Gemini 流式响应
pub(crate) fn create_stream(
    rx: mpsc::UnboundedReceiver<Result<String, OpenAIAdapterError>>,
    model: String,
) -> ChunkStream {
    Box::pin(GeminiChunkStream::new(rx, model))
}


