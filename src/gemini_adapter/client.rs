//! Gemini StreamGenerate HTTP 客户端

use std::io::{BufRead, BufReader};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use super::types::GeminiModelConfig;
use crate::openai_adapter::OpenAIAdapterError;

const GEMINI_BL: &str = "boq_assistant-bard-web-server_20260525.09_p0";

fn build_inner_array(prompt: &str, cfg: &GeminiModelConfig) -> Value {
    let mut inner = vec![Value::Null; 102];
    inner[0] = json!([prompt, 0, null, null, null, null, 0]);
    inner[1] = json!(["en"]);
    inner[2] = json!(["", "", "", null, null, null, null, null, null, ""]);
    inner[6] = json!([0]);
    inner[7] = json!(1);
    inner[10] = json!(1);
    inner[11] = json!(0);
    inner[17] = json!([[cfg.think]]);
    inner[18] = json!(0);
    inner[27] = json!(1);
    inner[30] = json!([4]);
    inner[41] = json!([2]);
    inner[53] = json!(0);
    inner[59] = json!(generate_client_id());
    inner[61] = json!([]);
    inner[68] = json!(1);
    inner[79] = json!(cfg.mode);
    Value::Array(inner)
}

fn generate_client_id() -> String {
    let parts: [u32; 4] = rand::random();
    format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:08x}{:04x}",
        parts[0],
        (parts[1] >> 16) as u16,
        ((parts[1] as u16) & 0x0fff) | 0x4000,
        (((parts[2] >> 16) as u16) & 0x3fff) | 0x8000,
        parts[2],
        parts[3] as u16
    )
}

fn build_body(prompt: &str, cfg: &GeminiModelConfig) -> String {
    let inner_array = build_inner_array(prompt, cfg);
    let inner_json = serde_json::to_string(&inner_array).expect("inner array serialization");
    let outer = json!([null, inner_json]);
    let outer_json = serde_json::to_string(&outer).expect("outer array serialization");
    format!("f.req={}", url_encode(&outer_json))
}

fn url_encode(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                result.push(byte as char);
            }
            b' ' => result.push_str("%20"),
            _ => result.push_str(&format!("%{:02X}", byte)),
        }
    }
    result
}

fn build_url() -> String {
    let reqid = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        % 1_000_000;
    format!(
        "https://gemini.google.com/_/BardChatUi/data/\
         assistant.lamda.BardFrontendService/StreamGenerate\
         ?bl={}&hl=en&_reqid={}&rt=c",
        GEMINI_BL, reqid
    )
}

fn build_agent(proxy_url: Option<&str>, timeout_secs: u64) -> ureq::Agent {
    let mut cfg_builder = ureq::config::Config::builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .max_redirects(0);
    if let Some(proxy) = proxy_url
        && let Ok(proxy_parsed) = ureq::Proxy::new(proxy)
    {
        cfg_builder = cfg_builder.proxy(Some(proxy_parsed));
    }
    ureq::Agent::new_with_config(cfg_builder.build())
}

fn build_request(
    agent: &ureq::Agent,
    url: &str,
) -> ureq::RequestBuilder<ureq::typestate::WithBody> {
    agent
        .post(url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Origin", "https://gemini.google.com")
        .header("Referer", "https://gemini.google.com/app")
        .header("X-Same-Domain", "1")
        .header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        )
}

fn fetch_body(response: ureq::http::Response<ureq::Body>) -> Result<String, OpenAIAdapterError> {
    let mut body = response.into_body();
    body.read_to_string().map_err(|e| {
        OpenAIAdapterError::ProviderError(format!("Gemini body read failed: {}", e))
    })
}

/// 从一行响应中提取文本字符串列表
pub(crate) fn extract_texts_from_line(line: &str) -> Vec<String> {
    if !line.contains("\"wrb.fr\"") || line.len() < 200 {
        return vec![];
    }
    let arr: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => return vec![],
    };
    let Some(inner_str) = arr
        .get(0)
        .and_then(|a| a.get(2))
        .and_then(|v| v.as_str())
    else {
        return vec![];
    };
    if inner_str.len() < 50 {
        return vec![];
    }
    let inner: Value = match serde_json::from_str(inner_str) {
        Ok(v) => v,
        Err(_) => return vec![],
    };
    let Some(parts) = inner.get(4).and_then(|v| v.as_array()) else {
        return vec![];
    };
    if parts.is_empty() {
        return vec![];
    }
    let mut texts = Vec::new();
    for part in parts {
        let Some(alt_list) = part.get(1).and_then(|v| v.as_array()) else {
            continue;
        };
        for t in alt_list {
            if let Some(s) = t.as_str()
                && !s.is_empty()
            {
                texts.push(s.to_string());
            }
        }
    }
    texts
}

/// 清理 Gemini 文本中的代码执行伪影
pub(crate) fn clean_text(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '`' && chars.peek() == Some(&'`') {
            let mut backtick_count = 1usize;
            while chars.next() == Some('`') {
                backtick_count += 1;
            }
            let mut tag = String::new();
            let mut found_code = false;
            for _ in 0..20 {
                match chars.next() {
                    Some(c) if c == '\n' || c == '\r' => {
                        found_code = tag.contains("code_");
                        if !found_code {
                            result.push_str("```");
                            result.push_str(&tag);
                            result.push(c);
                        }
                        break;
                    }
                    Some(c) => tag.push(c),
                    None => break,
                }
            }
            if found_code {
                let mut close_count = 0u32;
                loop {
                    match chars.next() {
                        Some('`') => close_count += 1,
                        Some('\n' | '\r' | _) => close_count = 0,
                        None => break,
                    }
                    if close_count as usize >= backtick_count {
                        let _ = chars.next_if(|&c| c == '\n');
                        break;
                    }
                }
            }
        } else {
            result.push(c);
        }
    }
    result.trim().to_string()
}

/// 发送非流式请求到 Gemini
pub(crate) fn send_request(
    prompt: &str,
    cfg: &GeminiModelConfig,
    proxy_url: Option<&str>,
    timeout_secs: u64,
) -> Result<String, OpenAIAdapterError> {
    let body = build_body(prompt, cfg);
    let url = build_url();
    let agent = build_agent(proxy_url, timeout_secs);
    let request = build_request(&agent, &url);

    let response = request.send(body).map_err(|e| {
        OpenAIAdapterError::ProviderError(format!("Gemini request failed: {}", e))
    })?;

    let status = response.status().as_u16();
    if status != 200 {
        let body_text = fetch_body(response).unwrap_or_else(|_| "<body unreadable>".to_string());
        return Err(OpenAIAdapterError::ProviderError(format!(
            "Gemini returned HTTP {}: {}",
            status,
            &body_text[..body_text.len().min(200)]
        )));
    }

    let raw = fetch_body(response)?;

    let mut last_text = String::new();
    for line in raw.lines() {
        for t in extract_texts_from_line(line) {
            if t.len() > last_text.len() {
                last_text = t;
            }
        }
    }

    Ok(clean_text(&last_text))
}

/// 发送流式请求到 Gemini，通过通道发送文本增量
pub(crate) fn send_request_stream(
    prompt: &str,
    cfg: &GeminiModelConfig,
    proxy_url: Option<&str>,
    timeout_secs: u64,
    tx: tokio::sync::mpsc::UnboundedSender<Result<String, OpenAIAdapterError>>,
) {
    let body = build_body(prompt, cfg);
    let url = build_url();
    let agent = build_agent(proxy_url, timeout_secs);
    let request = build_request(&agent, &url);

    let response = match request.send(body) {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(Err(OpenAIAdapterError::ProviderError(format!(
                "Gemini stream request failed: {}",
                e
            ))));
            return;
        }
    };

    let status = response.status().as_u16();
    if status != 200 {
        let body_text = fetch_body(response).unwrap_or_else(|_| "<body unreadable>".to_string());
        let _ = tx.send(Err(OpenAIAdapterError::ProviderError(format!(
            "Gemini returned HTTP {}: {}",
            status,
            &body_text[..body_text.len().min(200)]
        ))));
        return;
    }

    let body = response.into_body();
    let reader = BufReader::new(body.into_reader());
    let mut prev_text = String::new();

    for line_result in reader.lines() {
        let line = match line_result {
            Ok(l) => l,
            Err(e) => {
                let _ = tx.send(Err(OpenAIAdapterError::ProviderError(format!(
                    "Gemini read error: {}",
                    e
                ))));
                return;
            }
        };

        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            continue;
        }

        for t in extract_texts_from_line(trimmed) {
            if t.len() > prev_text.len() {
                let delta = clean_text(&t[prev_text.len()..]);
                if !delta.is_empty()
                    && tx.send(Ok(delta)).is_err()
                {
                    return;
                }
                prev_text = t;
            }
        }
    }
}
