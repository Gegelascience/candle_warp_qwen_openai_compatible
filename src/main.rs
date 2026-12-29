use anyhow::Result;
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::quantized_gemma3::ModelWeights as GemmaModel;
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
    model: Mutex<GemmaModel>,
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
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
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
    "gemma-3-4b-it".to_string()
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

// --- Formatage du template de chat Gemma ---

fn build_gemma_prompt(messages: &[ChatMessage], tools: &Option<Vec<Tool>>) -> String {
    let mut prompt = String::from("<bos>");

    // 1. Si des outils sont fournis, on injecte les instructions système en tête
    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            let mut compact_tools = String::new();
            for t in tool_list {
                let desc = t.function.description.as_deref().unwrap_or("");
                let short_desc: String = desc.chars().take(80).collect();
                // On extrait uniquement les noms des propriétés requises/disponibles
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

            prompt.push_str(&format!(
                "<start_of_turn>user\nOutils:\n{}\n\
                Pour appeler un outil, réponds UNIQUEMENT en JSON : {{\"name\":\"nom\",\"arguments\":{{...}}}}\n\
                Sinon réponds normalement.<end_of_turn>\n",
                compact_tools
            ));
        }
    }

    // 2. Ajout de l'historique de conversation
    for msg in messages {
        match msg.role.as_str() {
            "assistant" => {
                if let Some(calls) = &msg.tool_calls {
                    let call_str = serde_json::to_string(calls).unwrap_or_default();
                    prompt.push_str(&format!("<start_of_turn>model\n{}<end_of_turn>\n", call_str));
                } else if let Some(text) = &msg.content {
                    prompt.push_str(&format!("<start_of_turn>model\n{}<end_of_turn>\n", text));
                }
            }
            "tool" => {
                let result_text = msg.content.as_deref().unwrap_or("");
                prompt.push_str(&format!(
                    "<start_of_turn>user\nRésultat de l'outil : {}<end_of_turn>\n",
                    result_text
                ));
            }
            _ => {
                if let Some(text) = &msg.content {
                    prompt.push_str(&format!("<start_of_turn>user\n{}<end_of_turn>\n", text));
                }
            }
        }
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
    let prompt_text = build_gemma_prompt(&req.messages,&req.tools);
    let max_tokens = req.max_tokens;
    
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
            let _ = generate_stream(
                state,
                prompt_text,
                max_tokens,
                temp,
                has_tools,
                id,
                created,
                model_name,
                tx,
            );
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
            let eos_token = state.tokenizer.token_to_id("<end_of_turn>").unwrap_or(1);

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
    let eos_token = state.tokenizer.token_to_id("<end_of_turn>").unwrap_or(1);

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

    // 2. Prefill par morceaux de 256 tokens avec heartbeat SSE pour éviter le timeout Archestra
    let mut pos = 0;
    let mut last_logits = None;
    for chunk in prompt_tokens.chunks(256) {
        // Envoie un commentaire SSE invisible pour réinitialiser le timer de 300s d'Archestra
        let _ = tx.blocking_send(Ok(Event::default().comment("prefill")));

        let input = Tensor::new(chunk, &state.device)?.unsqueeze(0)?;
        let logits = model.forward(&input, pos)?;
        pos += chunk.len();
        last_logits = Some(logits);
    }

    println!("Prefill terminé, début de la génération...");
    let logits = last_logits
        .ok_or_else(|| anyhow::anyhow!("Prompt vide"))?
        .squeeze(0)?;
    let mut next_token = logits_processor.sample(&logits)?;

    let mut prev_text = String::new();
    let mut generated_tokens = Vec::new();
    // Si des outils sont présents, on met en tampon tant qu'on ne sait pas si c'est du JSON ou du texte
    let mut buffering_tool = has_tools;

    for index in 0..max_tokens {
        if next_token == eos_token {
            break;
        }
        generated_tokens.push(next_token);

        let full_text = state
            .tokenizer
            .decode(&generated_tokens, true)
            .map_err(anyhow::Error::msg)?;

        if buffering_tool {
            if index % 10 == 0 {
                let _ = tx.blocking_send(Ok(Event::default().comment("generating")));
            }

            let trimmed = full_text.trim_start();
            // Dès qu'on a assez de caractères pour voir que ce N'EST PAS du JSON (`{` ou ````)
            if !trimmed.is_empty() && !trimmed.starts_with('{') && !trimmed.starts_with('[') && !trimmed.starts_with("```") {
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
        let logits = model.forward(&input, prompt_len + index)?.squeeze(0)?;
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
    println!("Démarrage du serveur OpenAI compatible Gemma 3...");
    let device = Device::Cpu;
    let model_path = "models/gemma-3-4b-it-q4_0.gguf";
    let tokenizer_path = "models/tokenizer.json";
    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;
    let mut file = File::open(model_path)?;
    let content = gguf_file::Content::read(&mut file)?;
    let model = GemmaModel::from_gguf(content, &mut file, &device)?;
    let state = Arc::new(AppState {
        model: Mutex::new(model),
        tokenizer,
        device,
    });
    println!("mdel Gemma 3 chargé avec succès !");
    let state_filter = warp::any().map(move || Arc::clone(&state));
    // Endpoint OpenAI : POST /v1/chat/completions
    let chat_route = warp::post()
        .and(warp::path!("v1" / "chat" / "completions"))
        .and(warp::body::json())
        .and(state_filter)
        .and_then(chat_completions);
    // Endpoint OpenAI : GET /v1/models (utile pour la découverte automatique des clients)
    let models_route = warp::get().and(warp::path!("v1" / "models")).map(|| {
        warp::reply::json(&serde_json::json!({
        "object": "list",
        "data": [{
        "id": "gemma-3-4b-it",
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
