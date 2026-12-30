use anyhow::Result;
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_core::IndexOp;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::quantized_qwen2::ModelWeights as QwenModel;
use candle_transformers::utils::apply_repeat_penalty;
//use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::env;
use std::fs::File;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;
use warp::sse::Event;
use warp::{Filter, Reply};

struct AppState {
    model: Mutex<QwenModel>,
    tokenizer: Tokenizer,
    device: Device,
}

// --- Schémas compatibles OpenAI ---

#[derive(Deserialize, Serialize, Clone)]
struct Tool {
    #[serde(rename = "type")]
    tool_type: String,
    function: ToolFunction,
}

#[derive(Deserialize, Serialize, Clone)]
struct ToolFunction {
    name: String,
    description: Option<String>,
    parameters: Option<serde_json::Value>,
}

#[derive(Deserialize, Serialize, Clone)]
struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: String, // toujours "function"
    function: ToolCallFunction,
}

#[derive(Deserialize, Serialize, Clone)]
struct ToolCallFunction {
    name: String,
    arguments: String, // OpenAI exige une chaîne JSON sérialisée ici
}

#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize, Clone)]
struct ContentPart {
    #[serde(rename = "type")]
    part_type: String,
    text: Option<String>,
}

impl MessageContent {
    fn as_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| if p.part_type == "text" { p.text.clone() } else { None })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Deserialize, Clone)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<MessageContent>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Tool>>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default)]
    stream: bool,
}

fn default_model() -> String {
    "qwen-2.5-it".to_string()
}
fn default_max_tokens() -> usize {
    512
}
fn default_temperature() -> f64 {
    0.7
}

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: AssistantMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

// --- Schémas pour le Streaming SSE ---

#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
}

#[derive(Serialize)]
struct ChunkChoice {
    index: usize,
    delta: DeltaMessage,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct DeltaMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<DeltaToolCall>>,
}

#[derive(Serialize)]
struct DeltaToolCall {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    call_type: &'static str,
    function: ToolCallFunction,
}


fn make_keepalive_chunk(id: &str, created: u64, model_name: &str) -> Result<Event> {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model_name.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaMessage {
                role: None,
                content: Some(String::new()), // Chaîne vide valide au format OpenAI
                tool_calls: None,
            },
            finish_reason: None,
        }],
    };
    Ok(Event::default().data(serde_json::to_string(&chunk)?))
}


fn build_qwen_prompt(messages: &[ChatMessage], tools: &Option<Vec<Tool>>) -> String {
    let mut prompt = String::new();

    // 1. Bloc système + outils natifs Qwen 2.5
    prompt.push_str("<|im_start|>system\nTu es un assistant utile et précis.");
    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            let tools_json = serde_json::to_string(tool_list).unwrap_or_default();
            prompt.push_str(&format!(
                "\n\n# Tools\nYou may call one or more functions to assist with the user query.\n\
                You are provided with function signatures within <tools></tools> XML tags:\n\
                <tools>\n{}\n</tools>\n\n\
                For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
                <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>",
                tools_json
            ));
        }
    }
    prompt.push_str("<|im_end|>\n");

    // 2. Historique des messages
    for msg in messages {
        match msg.role.as_str() {
            "system" | "developer" => {
                let text = msg.content.as_ref().map(|c| c.as_text()).unwrap_or_default();
                if !text.trim().is_empty() {
                    prompt.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", text));
                }
            }
            "assistant" => {
                if let Some(calls) = &msg.tool_calls {
                    let mut body = String::new();
                    for c in calls {
                        body.push_str(&format!(
                            "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>\n",
                            c.function.name, c.function.arguments
                        ));
                    }
                    prompt.push_str(&format!("<|im_start|>assistant\n{}<|im_end|>\n", body.trim()));
                } else if let Some(c) = &msg.content {
                    prompt.push_str(&format!("<|im_start|>assistant\n{}<|im_end|>\n", c.as_text()));
                }
            }
            "tool" => {
                let text = msg.content.as_ref().map(|c| c.as_text()).unwrap_or_default();
                prompt.push_str(&format!(
                    "<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n",
                    text
                ));
            }
            _ => {
                let text = msg.content.as_ref().map(|c| c.as_text()).unwrap_or_default();
                prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", text));
            }
        }
    }

    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

// --- Formatage du template de chat Gemma ---

fn build_gemma_prompt(messages: &[ChatMessage], tools: &Option<Vec<Tool>>) -> String {
    let mut prompt = String::from("<bos>");
    let mut tools_prefix = String::new();

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            let mut compact_tools = String::new();
            for t in tool_list {
                let desc = t.function.description.as_deref().unwrap_or("");
                let short_desc: String = desc.chars().take(80).collect();
                let props = t
                    .function
                    .parameters
                    .as_ref()
                    .and_then(|p| p.get("properties"))
                    .and_then(|pr| pr.as_object())
                    .map(|obj| obj.keys().cloned().collect::<Vec<_>>().join(", "))
                    .unwrap_or_default();

                compact_tools.push_str(&format!("- {}({}): {}\n", t.function.name, props, short_desc));
            }

            tools_prefix = format!(
                "Outils disponibles:\n{}\nPour appeler un outil, réponds UNIQUEMENT en JSON: {{\"name\":\"nom\",\"arguments\":{{...}}}}\nSinon réponds normalement.\n\n",
                compact_tools
            );
        }
    }

    // Fusionne TOUS les messages consécutifs du même rôle en un seul tour
    let mut turns: Vec<(&str, String)> = Vec::new();
    for msg in messages {
        let role = match msg.role.as_str() {
            "assistant" => "model",
            _ => "user",
        };
        let text = if msg.role == "assistant" {
            if let Some(calls) = &msg.tool_calls {
                serde_json::to_string(calls).unwrap_or_default()
            } else {
                msg.content.as_ref().map(|c| c.as_text()).unwrap_or_default()
            }
        } else if msg.role == "tool" {
            let call_id = msg.tool_call_id.as_deref().unwrap_or("call");
            let content = msg.content.as_ref().map(|c| c.as_text()).unwrap_or_default();
            format!("Résultat outil ({}): {}", call_id, content)
        } else {
            msg.content.as_ref().map(|c| c.as_text()).unwrap_or_default()
        };

        if text.trim().is_empty() {
            continue;
        }

        if let Some(last) = turns.last_mut() {
            if last.0 == role {
                // Évite de répéter deux fois exactement le même texte (ex: "bonjour" + "bonjour")
                if !last.1.ends_with(&text) {
                    last.1.push_str("\n\n");
                    last.1.push_str(&text);
                }
                continue;
            }
        }
        turns.push((role, text));
    }

    // Place les outils en tête de l'unique tour "user"
    if !tools_prefix.is_empty() {
        if let Some(first_user) = turns.iter_mut().find(|(r, _)| *r == "user") {
            first_user.1 = format!("{}{}", tools_prefix, first_user.1);
        } else {
            turns.insert(0, ("user", tools_prefix));
        }
    }

    for (role, content) in turns {
        prompt.push_str(&format!("<start_of_turn>{}\n{}<end_of_turn>\n", role, content));
    }

    prompt.push_str("<start_of_turn>model\n");
    prompt
}

fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}


#[derive(Deserialize)]
struct ParsedToolCall {
    name: String,
    arguments: serde_json::Value,
}

fn try_parse_tool_call(raw_output: &str) -> Option<Vec<ToolCall>> {
    let cleaned = raw_output
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim_start_matches("<tool_call>").trim_end_matches("</tool_call>")
        .trim();

    // Cas 1 : Un seul outil appelé {"name": ..., "arguments": ...}
    if let Ok(parsed) = serde_json::from_str::<ParsedToolCall>(cleaned) {
        return Some(vec![ToolCall {
            id: format!("call_{}", Uuid::new_v4()),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: parsed.name,
                arguments: parsed.arguments.to_string(),
            },
        }]);
    }

    // Cas 2 : Plusieurs outils appelés en parallèle [{"name": ...}, {"name": ...}]
    if let Ok(parsed_list) = serde_json::from_str::<Vec<ParsedToolCall>>(cleaned) {
        if !parsed_list.is_empty() {
            return Some(
                parsed_list
                    .into_iter()
                    .map(|p| ToolCall {
                        id: format!("call_{}", Uuid::new_v4()),
                        call_type: "function".to_string(),
                        function: ToolCallFunction {
                            name: p.name,
                            arguments: p.arguments.to_string(),
                        },
                    })
                    .collect(),
            );
        }
    }

    None
}

// --- Handler principal /v1/chat/completions ---

async fn chat_completions(
    req: ChatCompletionRequest,
    state: Arc<AppState>,
) -> Result<Box<dyn Reply>, warp::Rejection> {
    let id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = current_timestamp();
    let model_name = req.model.clone();
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let prompt_text = build_qwen_prompt(&req.messages,&req.tools);
    let max_tokens = req.max_tokens.min(512);
    
    let temp = if req.temperature <= 0.0 {
        None
    } else {
        Some(req.temperature)
    };

    println!("Requête reçue : {} messages, {} outils", req.messages.len(), req.tools.as_ref().map_or(0, |t| t.len()));

    if req.stream {
        // Mode Streaming (SSE)
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
        
        tokio::task::spawn_blocking(move || {
            if let Err(e) = generate_stream(
                state,
                prompt_text,
                max_tokens,
                temp,
                has_tools,
                id,
                created,
                model_name,
                tx,
            ){
                eprintln!("ERREUR DANS GENERATE_STREAM : {:?}", e);
            };
        });

        let stream = ReceiverStream::new(rx);
        Ok(Box::new(warp::sse::reply(
            warp::sse::keep_alive().stream(stream),
        )))
    } else {
        // Mode Standard (JSON unique)
        let result = tokio::task::spawn_blocking(move || -> Result<(String, usize, usize)> {
            let tokens = state
                .tokenizer
                .encode(prompt_text, false)
                .map_err(anyhow::Error::msg)?;
            let prompt_tokens = tokens.get_ids().to_vec();
            let prompt_len = prompt_tokens.len();
            let eos_token = state.tokenizer.token_to_id("<|im_end|>").unwrap_or(151645);

            let mut logits_processor = LogitsProcessor::new(42, temp, Some(0.9));
            let mut model = state
                .model
                .lock()
                .map_err(|_| anyhow::anyhow!("Mutex lock error"))?;
            let mut generated_tokens = Vec::new();

            let input = Tensor::new(prompt_tokens.as_slice(), &state.device)?.unsqueeze(0)?;
            let logits = model.forward(&input, 0)?.squeeze(0)?;
            let mut next_token = logits_processor.sample(&logits)?;
            generated_tokens.push(next_token);

            for index in 0..max_tokens {
                if next_token == eos_token {
                    break;
                }
                let input = Tensor::new(&[next_token], &state.device)?.unsqueeze(0)?;
                let logits = model.forward(&input, prompt_len + index)?.squeeze(0)?;
                next_token = logits_processor.sample(&logits)?;
                generated_tokens.push(next_token);
            }

            let completion_len = generated_tokens.len();
            let text = state
                .tokenizer
                .decode(&generated_tokens, true)
                .map_err(anyhow::Error::msg)?;

            Ok((text, prompt_len, completion_len))
        })
        .await
        .map_err(|_| warp::reject::reject())?
        .map_err(|e| {
            eprintln!("Erreur d'inférence : {:?}", e);
            warp::reject::reject()
        })?;

        let (text, prompt_len, completion_len) = result;

        let detected_tools = if has_tools {
            try_parse_tool_call(&text)
        } else {
            None
        };

        let (message, finish_reason) = if let Some(tool_calls) = detected_tools {
            // Cas 1 : Gemma 3 a appelé un outil
            (
                AssistantMessage {
                    role: "assistant",
                    content: None,
                    tool_calls: Some(tool_calls),
                },
                "tool_calls",
            )
        } else {
            // Cas 2 : Réponse textuelle classique
            (
                AssistantMessage {
                    role: "assistant",
                    content: Some(text),
                    tool_calls: None,
                },
                "stop",
            )
        };

        let response = ChatCompletionResponse {
            id,
            object: "chat.completion",
            created,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message,
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: prompt_len,
                completion_tokens: completion_len,
                total_tokens: prompt_len + completion_len,
            },
        };


        Ok(Box::new(warp::reply::json(&response)))
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_stream(
    state: Arc<AppState>,
    prompt_text: String,
    max_tokens: usize,
    temp: Option<f64>,
    has_tools: bool,
    id: String,
    created: u64,
    model_name: String,
    tx: mpsc::Sender<Result<Event, Infallible>>,
) -> Result<()> {
    println!("Requête reçue : {}", prompt_text);
    let tokens = state
        .tokenizer
        .encode(prompt_text, false)
        .map_err(anyhow::Error::msg)?;
    let prompt_tokens = tokens.get_ids().to_vec();
    let prompt_len = prompt_tokens.len();
    let eos_token = state.tokenizer.token_to_id("<|im_end|>").unwrap_or(151645);


    let mut logits_processor = LogitsProcessor::new(42, temp, Some(0.9));
    // Vérifier si le client est toujours connecté avant de prendre le verrou
    if tx.is_closed() {
        return Ok(());
    }
    let mut model = state
        .model
        .lock()
        .map_err(|_| anyhow::anyhow!("Mutex lock error"))?;
    if tx.is_closed() {
        return Ok(());
    }

    // 1. Premier chunk : annonce du rôle "assistant"
    let first_chunk = ChatCompletionChunk {
        id: id.clone(),
        object: "chat.completion.chunk",
        created,
        model: model_name.clone(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaMessage {
                role: Some("assistant"),
                content: None,
                tool_calls: None,
            },
            finish_reason: None,
        }],
    };
    let _ = tx.blocking_send(Ok(Event::default().data(serde_json::to_string(&first_chunk)?)));

    println!("Début du prefill ({} tokens)...", prompt_len);
    let start_prefill = std::time::Instant::now();

    // 2. Prefill par morceaux de 256 tokens avec heartbeat SSE pour éviter le timeout Archestra
    let chunk_size = 256;
    let mut pos = 0;
    let mut last_logits = None;

    for chunk in prompt_tokens.chunks(chunk_size) {
        if tx.is_closed() {
            println!("Client déconnecté pendant le prefill.");
            return Ok(());
        }

        let input = Tensor::new(chunk, &state.device)?.unsqueeze(0)?;
        last_logits = Some(model.forward(&input, pos)?);
        pos += chunk.len();

        // Envoie un chunk OpenAI vide pour maintenir la connexion SSE active
        if let Ok(evt) = make_keepalive_chunk(&id, created, &model_name) {
            let _ = tx.blocking_send(Ok(evt));
        }
    }

    let raw_logits = last_logits.ok_or_else(|| anyhow::anyhow!("Prompt vide"))?;
    println!("Prefill terminé en {:?}", start_prefill.elapsed());

    println!("Prefill terminé, début de la génération...");
    /*let logits = last_logits
        .ok_or_else(|| anyhow::anyhow!("Prompt vide"))?
        .squeeze(0)?;*/
    
    println!("Shape des logits après prefill : {:?}", raw_logits.dims());

    // Si raw_logits est 3D (1, seq_len, vocab) ou 2D (seq_len, vocab), on prend uniquement le DERNIER token
    let logits = match raw_logits.dims() {
        [1, seq_len, _vocab] => raw_logits.i((0, seq_len - 1))?,
        [seq_len, _vocab] => raw_logits.i(seq_len - 1)?,
        _ => raw_logits.squeeze(0)?,
    };
    
    let mut next_token = logits_processor.sample(&logits)?;

    println!("Premier token échantillonné : {} ({:?})", next_token, state.tokenizer.id_to_token(next_token));

    let mut prev_text = String::new();
    let mut generated_tokens = Vec::new();
    // Si des outils sont présents, on met en tampon tant qu'on ne sait pas si c'est du JSON ou du texte
    let mut buffering_tool = has_tools;

    println!("Prefill terminé ! Premier token ID = {}", next_token);

    for index in 0..max_tokens {
        if tx.is_closed() {
            println!("Client déconnecté, arrêt de la génération.");
            return Ok(());
        }

        if next_token == eos_token {
            println!("Arrêt sur token fin ({}) à l'index {}", next_token, index);
            break;
        }
        generated_tokens.push(next_token);

        let full_text = state
            .tokenizer
            .decode(&generated_tokens, true)
            .map_err(anyhow::Error::msg)?;

        if buffering_tool {
            // Keepalive OpenAI valide tous les 5 tokens pour éviter tout timeout SSE
            if full_text.trim().ends_with('}') && try_parse_tool_call(&full_text).is_some() {
                println!("Outil JSON complet détecté au token {} !", index + 1);
                break;
            }
            if index % 5 == 0 {
                if let Ok(evt) = make_keepalive_chunk(&id, created, &model_name) {
                    let _ = tx.blocking_send(Ok(evt));
                }
            }

            let trimmed = full_text.trim_start();
            let looks_like_tool = trimmed.starts_with('{')
                || trimmed.starts_with('[')
                || trimmed.starts_with("```json")
                || (trimmed.starts_with("```") && trimmed.len() < 10);
            // Dès qu'on a assez de caractères pour voir que ce N'EST PAS du JSON (`{` ou ````)
            if !trimmed.is_empty() && !looks_like_tool {
                // Ce n'est pas un outil : on vide le tampon accumulé et on repasse en streaming normal
                buffering_tool = false;
                let chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: model_name.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: DeltaMessage {
                            role: None,
                            content: Some(full_text.clone()),
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                };
                if tx
                    .blocking_send(Ok(Event::default().data(serde_json::to_string(&chunk)?)))
                    .is_err()
                {
                    return Ok(());
                }
                prev_text = full_text;
            }
        } else if full_text.len() > prev_text.len() {
            // Streaming texte classique token par token
            let delta_text = full_text[prev_text.len()..].to_string();
            prev_text = full_text;

            let chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: DeltaMessage {
                        role: None,
                        content: Some(delta_text),
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
            };
            if tx
                .blocking_send(Ok(Event::default().data(serde_json::to_string(&chunk)?)))
                .is_err()
            {
                return Ok(());
            }
        }

        let input = Tensor::new(&[next_token], &state.device)?.unsqueeze(0)?;
        let step_logits = model.forward(&input, prompt_len + index)?;
        let mut logits = match step_logits.dims() {
            [1, seq_len, _] => step_logits.i((0, seq_len - 1))?,
            [seq_len, _] => step_logits.i(seq_len - 1)?,
            _ => step_logits.squeeze(0)?,
        };
        // Applique une pénalité de 1.15 sur les 64 derniers tokens générés pour casser les boucles
        let start_at = generated_tokens.len().saturating_sub(64);
        logits = apply_repeat_penalty(&logits, 1.15, &generated_tokens[start_at..])?;

        next_token = logits_processor.sample(&logits)?;
    }

    // 3. Fin de génération : si on était en mode tampon, on parse l'outil ou on envoie le texte
    let mut finish_reason = "stop";

    if buffering_tool {
        let final_text = state
            .tokenizer
            .decode(&generated_tokens, true)
            .map_err(anyhow::Error::msg)?;

        if let Some(calls) = try_parse_tool_call(&final_text) {
            finish_reason = "tool_calls";
            let delta_calls: Vec<DeltaToolCall> = calls
                .into_iter()
                .enumerate()
                .map(|(i, c)| DeltaToolCall {
                    index: i,
                    id: c.id,
                    call_type: "function",
                    function: c.function,
                })
                .collect();

            let tool_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: DeltaMessage {
                        role: None,
                        content: None,
                        tool_calls: Some(delta_calls),
                    },
                    finish_reason: None,
                }],
            };
            let _ = tx.blocking_send(Ok(Event::default().data(serde_json::to_string(&tool_chunk)?)));
        } else {
            // Le texte commençait par `{` mais n'était pas un outil valide : on l'envoie en texte brut
            let fallback_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: DeltaMessage {
                        role: None,
                        content: Some(final_text),
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
            };
            let _ = tx.blocking_send(Ok(Event::default().data(serde_json::to_string(&fallback_chunk)?)));
        }
    }

    // 4. Chunk final avec `finish_reason` ("stop" ou "tool_calls") + `[DONE]`
    println!("Fin du stream : {} tokens générés, finish_reason = {}", generated_tokens.len(), finish_reason);
    let end_chunk = ChatCompletionChunk {
        id,
        object: "chat.completion.chunk",
        created,
        model: model_name,
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaMessage {
                role: None,
                content: None,
                tool_calls: None,
            },
            finish_reason: Some(finish_reason),
        }],
    };
    let _ = tx.blocking_send(Ok(Event::default().data(serde_json::to_string(&end_chunk)?)));
    let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));

    Ok(())
}


#[tokio::main]
async fn main() -> Result<()> {
    // 1. Force l'utilisation de tous les cœurs CPU par Candle avant tout calcul
    let num_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    unsafe {
        env::set_var("RAYON_NUM_THREADS", num_cpus.to_string());
    }
    println!(
        "Démarrage du serveur OpenAI compatible Gemma 3 ({} threads CPU)...",
        num_cpus
    );

    let device = Device::new_cuda(0)
    .map_err(|e| anyhow::anyhow!("Impossible d'initialiser CUDA (vérifiez le NVIDIA CUDA Toolkit) : {}", e))?;
    println!("GPU CUDA initialisé avec succès !");
    let model_path =
        env::var("MODEL_PATH").unwrap_or_else(|_| "models/qwen2.5-7b-instruct-q3_k_m.gguf".to_string());
    let tokenizer_path =
        env::var("TOKENIZER_PATH").unwrap_or_else(|_| "models/tokenizer.json".to_string());

    let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;
    let mut file = File::open(&model_path)?;
    let content = gguf_file::Content::read(&mut file)?;
    let model = QwenModel::from_gguf(content, &mut file, &device)?;

    let state = Arc::new(AppState {
        model: Mutex::new(model),
        tokenizer,
        device,
    });
    println!("Modèle Gemma 3 chargé avec succès !");

    let state_filter = warp::any().map(move || Arc::clone(&state));

    // Endpoint OpenAI : POST /v1/chat/completions
    let chat_route = warp::post()
        .and(warp::path!("v1" / "chat" / "completions"))
        .and(warp::body::json())
        .and(state_filter)
        .and_then(chat_completions);

    // Endpoint OpenAI : GET /v1/models
    let models_route = warp::get().and(warp::path!("v1" / "models")).map(|| {
        warp::reply::json(&serde_json::json!({
            "object": "list",
            "data": [{
                "id": "qwen-2.5-it",
                "object": "model",
                "owned_by": "google"
            }]
        }))
    });

    let port: u16 = env::var("PORT")
        .unwrap_or_else(|_| "8080".to_string())
        .parse()?;
    println!("Serveur en écoute sur le port {}...", port);
    warp::serve(chat_route.or(models_route))
        .run(([0, 0, 0, 0], port))
        .await;

    Ok(())
}
