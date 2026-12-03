use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::runtime::Runtime;

#[macro_use]
extern crate gmod;

// Global HTTP client and async runtime
static mut CLIENT: Option<Client> = None;
static mut RUNTIME: Option<Runtime> = None;

// Cache for IsRunning function
struct RunningCache {
    is_running: bool,
    last_check: Instant,
    first_check_done: bool,
}

static mut RUNNING_CACHE: Option<Arc<Mutex<RunningCache>>> = None;
const CACHE_DURATION: Duration = Duration::from_secs(2);
const IS_RUNNING_TIMEOUT: Duration = Duration::from_secs(2);

// Callback queue for async operations
#[derive(Debug)]
enum CallbackData {
    Json(serde_json::Value),
    Chunk(serde_json::Value),
    Release,
    ListModels { models: Vec<ModelInfo> },
    GetModelInfo { license: String, modelfile: String, parameters: String, template: String },
    IsModelAvailable { is_available: bool },
    Embeddings { model: String, embeddings: Vec<Vec<f64>> },
    GetRunningModels { models: Vec<RunningModelInfo> },
    Error { message: String },
}

struct CallbackResult {
    callback_ref: i32,
    data: CallbackData,
}

impl CallbackResult {
    fn releases_ref(&self) -> bool {
        !matches!(self.data, CallbackData::Chunk(_))
    }
}

static mut CALLBACK_QUEUE: Option<Arc<Mutex<Vec<CallbackResult>>>> = None;

#[derive(Deserialize)]
struct ErrorResponse {
    error: String,
}

const REQUEST_FIELDS: &[&str] = &["think", "format", "keep_alive", "images", "suffix", "raw", "template", "context", "tools"];
const ARRAY_KEYS: &[&str] = &["images", "stop", "required", "enum", "tools", "tool_calls", "messages", "context"];

struct RequestOptions {
    fields: serde_json::Map<String, serde_json::Value>,
    options: serde_json::Map<String, serde_json::Value>,
    stream_ref: Option<i32>,
}

#[derive(Clone, Copy)]
enum Completion {
    Generate,
    Chat,
}

#[derive(Default)]
struct CompletionState {
    model: String,
    role: String,
    text: String,
    thinking: String,
    tool_calls: Vec<serde_json::Value>,
    context: Option<serde_json::Value>,
    done_reason: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
struct ModelInfo {
    name: String,
    modified_at: String,
    size: u64,
    digest: String,
    details: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Debug)]
struct ModelsResponse {
    models: Vec<ModelInfo>,
}

#[derive(Serialize, Deserialize, Debug)]
struct ShowRequest {
    name: String,
}

#[derive(Serialize, Deserialize, Debug)]
struct ShowResponse {
    license: Option<String>,
    modelfile: Option<String>,
    parameters: Option<String>,
    template: Option<String>,
    details: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Debug)]
struct EmbedRequest {
    model: String,
    input: serde_json::Value, // Can be string or array of strings
    truncate: Option<bool>,
    options: Option<HashMap<String, serde_json::Value>>,
}

#[derive(Serialize, Deserialize, Debug)]
struct EmbedResponse {
    model: String,
    embeddings: Vec<Vec<f64>>,
    total_duration: Option<u64>,
    load_duration: Option<u64>,
    prompt_eval_count: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug)]
struct RunningModelInfo {
    name: String,
    model: String,
    size: u64,
    digest: String,
    details: Option<serde_json::Value>,
    expires_at: Option<String>,
    size_vram: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug)]
struct RunningModelsResponse {
    models: Vec<RunningModelInfo>,
}

// Configuration for Ollama connection
struct OllamaConfig {
    base_url: String,
    timeout: Duration,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:11434".to_string(),
            timeout: Duration::from_secs(30),
        }
    }
}

static mut CONFIG: Option<OllamaConfig> = None;

fn normalize_model_name(model_name: &str) -> String {
    if model_name.contains(':') {
        model_name.to_string()
    } else {
        format!("{}:latest", model_name)
    }
}

fn get_config() -> &'static OllamaConfig {
    unsafe {
        let ptr = std::ptr::addr_of_mut!(CONFIG);
        (*ptr).get_or_insert_with(OllamaConfig::default)
    }
}

fn get_client() -> &'static Client {
    unsafe {
        let ptr = std::ptr::addr_of_mut!(CLIENT);
        (*ptr).get_or_insert_with(|| {
            Client::builder()
                .timeout(get_config().timeout)
                .build()
                .expect("Failed to create HTTP client")
        })
    }
}

fn get_runtime() -> &'static Runtime {
    unsafe {
        let ptr = std::ptr::addr_of_mut!(RUNTIME);
        (*ptr).get_or_insert_with(|| {
            Runtime::new().expect("Failed to create async runtime")
        })
    }
}

fn get_callback_queue() -> Arc<Mutex<Vec<CallbackResult>>> {
    unsafe {
        let ptr = std::ptr::addr_of_mut!(CALLBACK_QUEUE);
        (*ptr).get_or_insert_with(|| {
            Arc::new(Mutex::new(Vec::new()))
        }).clone()
    }
}

fn get_running_cache() -> Arc<Mutex<RunningCache>> {
    unsafe {
        let ptr = std::ptr::addr_of_mut!(RUNNING_CACHE);
        (*ptr).get_or_insert_with(|| {
            Arc::new(Mutex::new(RunningCache {
                is_running: false,
                last_check: Instant::now() - CACHE_DURATION, // Force initial check
                first_check_done: false,
            }))
        }).clone()
    }
}

const MAX_TABLE_DEPTH: u32 = 16;

unsafe fn lua_to_json(lua: gmod::lua::State, index: i32, depth: u32, key: Option<&str>) -> Result<serde_json::Value, String> {
    match lua.lua_type(index) {
        gmod::lua::LUA_TBOOLEAN => Ok(serde_json::Value::Bool(lua.get_boolean(index))),
        gmod::lua::LUA_TNUMBER => {
            let number = lua.to_number(index);
            if number.fract() == 0.0 && number.abs() < 9007199254740992.0 {
                Ok(serde_json::Value::from(number as i64))
            } else {
                serde_json::Number::from_f64(number)
                    .map(serde_json::Value::Number)
                    .ok_or_else(|| format!("invalid number {}", number))
            }
        }
        gmod::lua::LUA_TSTRING => Ok(serde_json::Value::String(lua.get_string(index).unwrap_or_default().into_owned())),
        gmod::lua::LUA_TTABLE => lua_table_to_json(lua, index, depth, key),
        other => Err(format!("unsupported value type {}", lua.lua_type_name(other))),
    }
}

unsafe fn lua_table_to_json(lua: gmod::lua::State, index: i32, depth: u32, key: Option<&str>) -> Result<serde_json::Value, String> {
    if depth >= MAX_TABLE_DEPTH {
        return Err("table is nested too deeply".to_string());
    }

    let mut array: Vec<(i64, serde_json::Value)> = Vec::new();
    let mut object = serde_json::Map::new();

    lua.push_nil();
    while lua.next(index) != 0 {
        let result = match lua.lua_type(-2) {
            gmod::lua::LUA_TNUMBER => {
                let number = lua.to_number(-2);
                lua_to_json(lua, lua.get_top(), depth + 1, None).map(|value| {
                    if number.fract() == 0.0 && number >= 1.0 {
                        array.push((number as i64, value));
                    } else {
                        object.insert(number.to_string(), value);
                    }
                })
            }
            gmod::lua::LUA_TSTRING => {
                let name = lua.get_string(-2).unwrap_or_default().into_owned();
                lua_to_json(lua, lua.get_top(), depth + 1, Some(&name)).map(|value| {
                    object.insert(name, value);
                })
            }
            _ => Err("table keys must be strings or numbers".to_string()),
        };

        if let Err(err) = result {
            lua.pop_n(2);
            return Err(err);
        }

        lua.pop();
    }

    if array.is_empty() && object.is_empty() {
        return Ok(match key {
            Some(key) if ARRAY_KEYS.contains(&key) => serde_json::Value::Array(Vec::new()),
            _ => serde_json::Value::Object(object),
        });
    }

    array.sort_by_key(|(key, _)| *key);
    let is_sequence = array.iter().enumerate().all(|(i, (key, _))| *key == i as i64 + 1);

    if object.is_empty() && is_sequence {
        return Ok(serde_json::Value::Array(array.into_iter().map(|(_, value)| value).collect()));
    }

    for (key, value) in array {
        object.insert(key.to_string(), value);
    }

    Ok(serde_json::Value::Object(object))
}

unsafe fn json_to_lua(lua: gmod::lua::State, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => lua.push_nil(),
        serde_json::Value::Bool(boolean) => lua.push_boolean(*boolean),
        serde_json::Value::Number(number) => lua.push_number(number.as_f64().unwrap_or(0.0)),
        serde_json::Value::String(string) => lua.push_string(string),
        serde_json::Value::Array(values) => {
            lua.new_table();
            for (i, value) in values.iter().enumerate() {
                json_to_lua(lua, value);
                lua.raw_seti(-2, (i + 1) as i32);
            }
        }
        serde_json::Value::Object(map) => {
            lua.new_table();
            for (key, value) in map {
                if value.is_null() {
                    continue;
                }
                lua.push_string(key);
                json_to_lua(lua, value);
                lua.set_table(-3);
            }
        }
    }
}

unsafe fn read_request_options(lua: gmod::lua::State, index: i32) -> RequestOptions {
    let mut request_options = RequestOptions {
        fields: serde_json::Map::new(),
        options: serde_json::Map::new(),
        stream_ref: None,
    };

    if lua.get_top() < index || lua.is_nil(index) {
        return request_options;
    }

    if !lua.is_table(index) {
        lua.error("Options must be a table");
    }

    let mut has_stream = false;

    lua.push_nil();
    while lua.next(index) != 0 {
        if lua.lua_type(-2) != gmod::lua::LUA_TSTRING {
            lua.error("Option names must be strings");
        }

        let name = lua.get_string(-2).unwrap_or_default().into_owned();

        if name == "stream" {
            if lua.is_function(-1) {
                has_stream = true;
            } else if !lua.is_nil(-1) {
                lua.error("Option 'stream' must be a function");
            }
        } else {
            let value = match lua_to_json(lua, lua.get_top(), 0, Some(&name)) {
                Ok(value) => value,
                Err(err) => lua.error(format!("Invalid option '{}': {}", name, err)),
            };

            if name == "think" && !value.is_boolean() && !value.is_string() {
                lua.error("Option 'think' must be a boolean or a string");
            }

            if REQUEST_FIELDS.contains(&name.as_str()) {
                request_options.fields.insert(name, value);
            } else {
                request_options.options.insert(name, value);
            }
        }

        lua.pop();
    }

    if has_stream {
        lua.get_field(index, lua_string!("stream"));
        request_options.stream_ref = Some(lua.reference());
    }

    request_options
}

async fn post_json<B: Serialize, T: serde::de::DeserializeOwned>(client: &Client, url: &str, body: &B) -> Result<T, String> {
    let response = client.post(url).json(body).send().await.map_err(|e| e.to_string())?;
    let status = response.status();
    let bytes = response.bytes().await.map_err(|e| e.to_string())?;

    if !status.is_success() {
        return Err(match serde_json::from_slice::<ErrorResponse>(&bytes) {
            Ok(response) => response.error,
            Err(_) => format!("HTTP {}", status),
        });
    }

    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn json_str<'a>(value: &'a serde_json::Value, key: &str) -> &'a str {
    value.get(key).and_then(|value| value.as_str()).unwrap_or_default()
}

impl CompletionState {
    fn add_chunk(&mut self, kind: Completion, chunk: &serde_json::Value) -> Option<serde_json::Value> {
        if let Some(model) = chunk.get("model").and_then(|model| model.as_str()) {
            self.model = model.to_string();
        }
        if let Some(reason) = chunk.get("done_reason").and_then(|reason| reason.as_str()) {
            self.done_reason = Some(reason.to_string());
        }

        let mut delta = serde_json::Map::new();

        let (source, text_key) = match kind {
            Completion::Generate => {
                if let Some(context) = chunk.get("context") {
                    self.context = Some(context.clone());
                }
                (chunk, "response")
            }
            Completion::Chat => {
                let message = chunk.get("message").unwrap_or(&serde_json::Value::Null);
                if let Some(role) = message.get("role").and_then(|role| role.as_str()) {
                    self.role = role.to_string();
                }
                if let Some(calls) = message.get("tool_calls").and_then(|calls| calls.as_array()) {
                    if !calls.is_empty() {
                        self.tool_calls.extend(calls.iter().cloned());
                        delta.insert("tool_calls".to_string(), serde_json::Value::Array(calls.clone()));
                    }
                }
                (message, "content")
            }
        };

        let text = json_str(source, text_key);
        if !text.is_empty() {
            self.text.push_str(text);
            delta.insert(text_key.to_string(), serde_json::Value::from(text));
        }

        let thinking = json_str(source, "thinking");
        if !thinking.is_empty() {
            self.thinking.push_str(thinking);
            delta.insert("thinking".to_string(), serde_json::Value::from(thinking));
        }

        if delta.is_empty() {
            None
        } else {
            Some(serde_json::Value::Object(delta))
        }
    }

    fn finish(self, kind: Completion) -> serde_json::Value {
        let mut result = serde_json::Map::new();
        result.insert("model".to_string(), serde_json::Value::from(self.model));
        if let Some(reason) = self.done_reason {
            result.insert("done_reason".to_string(), serde_json::Value::from(reason));
        }

        match kind {
            Completion::Generate => {
                result.insert("response".to_string(), serde_json::Value::from(self.text));
                if !self.thinking.is_empty() {
                    result.insert("thinking".to_string(), serde_json::Value::from(self.thinking));
                }
                if let Some(context) = self.context {
                    result.insert("context".to_string(), context);
                }
            }
            Completion::Chat => {
                let mut message = serde_json::Map::new();
                message.insert("role".to_string(), serde_json::Value::from(self.role));
                message.insert("content".to_string(), serde_json::Value::from(self.text));
                if !self.thinking.is_empty() {
                    message.insert("thinking".to_string(), serde_json::Value::from(self.thinking));
                }
                if !self.tool_calls.is_empty() {
                    message.insert("tool_calls".to_string(), serde_json::Value::Array(self.tool_calls));
                }

                for (key, value) in &message {
                    result.insert(key.clone(), value.clone());
                }
                result.insert("message".to_string(), serde_json::Value::Object(message));
            }
        }

        serde_json::Value::Object(result)
    }
}

async fn run_completion(
    client: &Client,
    url: &str,
    body: &serde_json::Value,
    kind: Completion,
    stream_ref: Option<i32>,
    queue: &Mutex<Vec<CallbackResult>>,
) -> Result<serde_json::Value, String> {
    let mut state = CompletionState::default();

    let Some(stream_ref) = stream_ref else {
        let response: serde_json::Value = post_json(client, url, body).await?;
        state.add_chunk(kind, &response);
        return Ok(state.finish(kind));
    };

    let mut response = client.post(url).json(body).send().await.map_err(|e| e.to_string())?;
    let status = response.status();

    if !status.is_success() {
        let bytes = response.bytes().await.map_err(|e| e.to_string())?;
        return Err(match serde_json::from_slice::<ErrorResponse>(&bytes) {
            Ok(response) => response.error,
            Err(_) => format!("HTTP {}", status),
        });
    }

    let mut buffer: Vec<u8> = Vec::new();
    let mut finished = false;

    while !finished {
        match response.chunk().await.map_err(|e| e.to_string())? {
            Some(bytes) => buffer.extend_from_slice(&bytes),
            None => {
                finished = true;
                buffer.push(b'\n');
            }
        }

        while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = buffer.drain(..=position).collect();
            let line = line.trim_ascii();
            if line.is_empty() {
                continue;
            }

            let chunk: serde_json::Value = serde_json::from_slice(line).map_err(|e| e.to_string())?;
            if let Some(error) = chunk.get("error").and_then(|error| error.as_str()) {
                return Err(error.to_string());
            }

            if let Some(delta) = state.add_chunk(kind, &chunk) {
                queue.lock().unwrap().push(CallbackResult {
                    callback_ref: stream_ref,
                    data: CallbackData::Chunk(delta),
                });
            }
        }
    }

    Ok(state.finish(kind))
}

fn spawn_completion(kind: Completion, endpoint: &str, body: serde_json::Value, callback_ref: i32, stream_ref: Option<i32>) {
    let client = get_client().clone();
    let url = format!("{}/api/{}", get_config().base_url, endpoint);
    let queue = get_callback_queue();

    get_runtime().spawn(async move {
        let data = match run_completion(&client, &url, &body, kind, stream_ref, &queue).await {
            Ok(result) => CallbackData::Json(result),
            Err(e) => CallbackData::Error { message: format!("Error: {}", e) },
        };

        let mut queue = queue.lock().unwrap();
        queue.push(CallbackResult { callback_ref, data });
        if let Some(stream_ref) = stream_ref {
            queue.push(CallbackResult { callback_ref: stream_ref, data: CallbackData::Release });
        }
    });
}

fn update_running_status_async() {
    let client = get_client().clone();
    let config = get_config();
    let url = format!("{}/api/tags", config.base_url);
    let runtime = get_runtime();
    let cache = get_running_cache();

    runtime.spawn(async move {
        let is_running = match client.get(&url).timeout(IS_RUNNING_TIMEOUT).send().await {
            Ok(response) => response.status().is_success(),
            Err(_) => false,
        };

        // Update cache
        if let Ok(mut cache_guard) = cache.lock() {
            cache_guard.is_running = is_running;
            cache_guard.last_check = Instant::now();
            cache_guard.first_check_done = true;
        }
    });
}

#[lua_function]
fn ollama_set_config(lua: gmod::lua::State) -> i32 {
    unsafe {
        let base_url = lua.check_string(1).to_string();
        let timeout_secs = if lua.get_top() >= 2 && !lua.is_nil(2) {
            lua.to_number(2) as u64
        } else {
            30
        };

        CONFIG = Some(OllamaConfig {
            base_url,
            timeout: Duration::from_secs(timeout_secs),
        });

        // Reset client to use new config
        CLIENT = None;

        0
    }
}

#[lua_function]
fn ollama_generate(lua: gmod::lua::State) -> i32 {
    unsafe {
        let model = normalize_model_name(&lua.check_string(1));
        let prompt = lua.check_string(2).to_string();

        // Optional system prompt
        let system = if lua.get_top() >= 3 && !lua.is_nil(3) {
            Some(lua.check_string(3).to_string())
        } else {
            None
        };

            // Callback function is required
        if lua.get_top() < 4 || !lua.is_function(4) {
            lua.error("Callback function is required");
        }

        let request_options = read_request_options(lua, 5);

        lua.push_value(4);
        let callback_ref = lua.reference();

        let mut body = completion_body(model, request_options.fields, request_options.options, request_options.stream_ref);
        body.insert("prompt".to_string(), serde_json::Value::from(prompt));
        if let Some(system) = system {
            body.insert("system".to_string(), serde_json::Value::from(system));
        }

        spawn_completion(Completion::Generate, "generate", serde_json::Value::Object(body), callback_ref, request_options.stream_ref);

        0
    }
}

fn completion_body(
    model: String,
    fields: serde_json::Map<String, serde_json::Value>,
    options: serde_json::Map<String, serde_json::Value>,
    stream_ref: Option<i32>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut body = fields;
    body.insert("model".to_string(), serde_json::Value::from(model));
    body.insert("stream".to_string(), serde_json::Value::Bool(stream_ref.is_some()));
    if !options.is_empty() {
        body.insert("options".to_string(), serde_json::Value::Object(options));
    }
    body
}

#[lua_function]
fn ollama_chat(lua: gmod::lua::State) -> i32 {
    unsafe {
        let model = normalize_model_name(&lua.check_string(1));

        // Check if second argument is a table (messages)
        if !lua.is_table(2) {
            lua.error("Second argument must be a table of messages");
        }

        let messages = match lua_table_to_json(lua, 2, 0, Some("messages")) {
            Ok(messages @ serde_json::Value::Array(_)) => messages,
            Ok(_) => lua.error("Messages must be an array of tables"),
            Err(err) => lua.error(format!("Invalid messages: {}", err)),
        };

        // Callback function is required
        if lua.get_top() < 3 || !lua.is_function(3) {
            lua.error("Callback function is required");
        }

        let request_options = read_request_options(lua, 4);

        lua.push_value(3);
        let callback_ref = lua.reference();

        let mut body = completion_body(model, request_options.fields, request_options.options, request_options.stream_ref);
        body.insert("messages".to_string(), messages);

        spawn_completion(Completion::Chat, "chat", serde_json::Value::Object(body), callback_ref, request_options.stream_ref);

        0
    }
}

#[lua_function]
fn ollama_list_models(lua: gmod::lua::State) -> i32 {
    unsafe {
        // Callback function is required
        if lua.get_top() < 1 || !lua.is_function(1) {
            lua.error("Callback function is required");
        }

        lua.push_value(1);
        let callback_ref = lua.reference();

        let client = get_client().clone();
        let config = get_config();
        let url = format!("{}/api/tags", config.base_url);
        let runtime = get_runtime();
        let queue = get_callback_queue();

        // Async execution with callback
        runtime.spawn(async move {
            let result = async {
                client.get(&url)
                    .send()
                    .await?
                    .json::<ModelsResponse>()
                    .await
            }.await;

                    // Queue the callback result
            let callback_result = match result {
                Ok(response) => CallbackResult {
                    callback_ref,
                    data: CallbackData::ListModels {
                        models: response.models,
                    },
                },
                Err(e) => CallbackResult {
                    callback_ref,
                    data: CallbackData::Error {
                        message: format!("Error: {}", e),
                    },
                },
            };

            queue.lock().unwrap().push(callback_result);
        });

        0
    }
}

#[lua_function]
fn ollama_get_model_info(lua: gmod::lua::State) -> i32 {
    unsafe {
        let model_name = normalize_model_name(&lua.check_string(1));

        // Callback function is required
        if lua.get_top() < 2 || !lua.is_function(2) {
            lua.error("Callback function is required");
        }

        lua.push_value(2);
        let callback_ref = lua.reference();

        let request = ShowRequest {
            name: model_name.clone(),
        };

        let client = get_client().clone();
        let config = get_config();
        let url = format!("{}/api/show", config.base_url);
        let runtime = get_runtime();
        let queue = get_callback_queue();

        // Async execution with callback
        runtime.spawn(async move {
            let result = async {
                client.post(&url)
                    .json(&request)
                    .send()
                    .await?
                    .json::<ShowResponse>()
                    .await
            }.await;

            // Queue the callback result
            let callback_result = match result {
                Ok(response) => CallbackResult {
                    callback_ref,
                    data: CallbackData::GetModelInfo {
                        license: response.license.unwrap_or_else(|| "".to_string()),
                        modelfile: response.modelfile.unwrap_or_else(|| "".to_string()),
                        parameters: response.parameters.unwrap_or_else(|| "".to_string()),
                        template: response.template.unwrap_or_else(|| "".to_string()),
                    },
                },
                Err(e) => CallbackResult {
                    callback_ref,
                    data: CallbackData::Error {
                        message: format!("Error: {}", e),
                    },
                },
            };

            queue.lock().unwrap().push(callback_result);
        });

        0
    }
}

#[lua_function]
fn ollama_is_model_available(lua: gmod::lua::State) -> i32 {
    unsafe {
        let model_name = normalize_model_name(&lua.check_string(1));

        // Callback function is required
        if lua.get_top() < 2 || !lua.is_function(2) {
            lua.error("Callback function is required");
        }

        lua.push_value(2);
        let callback_ref = lua.reference();

        let client = get_client().clone();
        let config = get_config();
        let url = format!("{}/api/tags", config.base_url);
        let runtime = get_runtime();
        let queue = get_callback_queue();

        // Async execution with callback
        runtime.spawn(async move {
            let result = async {
                client.get(&url)
                    .send()
                    .await?
                    .json::<ModelsResponse>()
                    .await
            }.await;

            // Queue the callback result
            let callback_result = match result {
                Ok(response) => {
                    let is_available = response.models.iter().any(|model| model.name == model_name);
                    CallbackResult {
                        callback_ref,
                        data: CallbackData::IsModelAvailable { is_available },
                    }
                },
                Err(e) => CallbackResult {
                    callback_ref,
                    data: CallbackData::Error {
                        message: format!("Error: {}", e),
                    },
                },
            };

            queue.lock().unwrap().push(callback_result);
        });

        0
    }
}

#[lua_function]
fn ollama_generate_embeddings(lua: gmod::lua::State) -> i32 {
    unsafe {
        let model = normalize_model_name(&lua.check_string(1));

        // Second argument can be a string or table of strings
        let input = if lua.is_table(2) {
            // Handle array of strings
            let mut inputs = Vec::new();
            let mut i = 1;
            loop {
                lua.push_integer(i as isize);
                lua.get_table(2);

                if lua.is_nil(-1) {
                    lua.pop();
                    break;
                }

                if let Some(text) = lua.get_string(-1) {
                    inputs.push(text.to_string());
                }

                lua.pop();
                i += 1;
            }
            serde_json::Value::Array(inputs.into_iter().map(serde_json::Value::String).collect())
        } else {
            // Handle single string
            let text = lua.check_string(2).to_string();
            serde_json::Value::String(text)
        };

        // Callback function is required
        if lua.get_top() < 3 || !lua.is_function(3) {
            lua.error("Callback function is required");
        }

        lua.push_value(3);
        let callback_ref = lua.reference();

        let request = EmbedRequest {
            model: model.clone(),
            input,
            truncate: Some(true),
            options: None,
        };

        let client = get_client().clone();
        let config = get_config();
        let url = format!("{}/api/embed", config.base_url);
        let runtime = get_runtime();
        let queue = get_callback_queue();

        // Async execution with callback
        runtime.spawn(async move {
            let result = async {
                client.post(&url)
                    .json(&request)
                    .send()
                    .await?
                    .json::<EmbedResponse>()
                    .await
            }.await;

            // Queue the callback result
            let callback_result = match result {
                Ok(response) => CallbackResult {
                    callback_ref,
                    data: CallbackData::Embeddings {
                        model: response.model,
                        embeddings: response.embeddings,
                    },
                },
                Err(e) => CallbackResult {
                    callback_ref,
                    data: CallbackData::Error {
                        message: format!("Error: {}", e),
                    },
                },
            };

            queue.lock().unwrap().push(callback_result);
        });

        0
    }
}

#[lua_function]
fn ollama_get_running_models(lua: gmod::lua::State) -> i32 {
    unsafe {
        // Callback function is required
        if lua.get_top() < 1 || !lua.is_function(1) {
            lua.error("Callback function is required");
        }

        lua.push_value(1);
        let callback_ref = lua.reference();

        let client = get_client().clone();
        let config = get_config();
        let url = format!("{}/api/ps", config.base_url);
        let runtime = get_runtime();
        let queue = get_callback_queue();

        // Async execution with callback
        runtime.spawn(async move {
            let result = async {
                client.get(&url)
                    .send()
                    .await?
                    .json::<RunningModelsResponse>()
                    .await
            }.await;

            // Queue the callback result
            let callback_result = match result {
                Ok(response) => CallbackResult {
                    callback_ref,
                    data: CallbackData::GetRunningModels {
                        models: response.models,
                    },
                },
                Err(e) => CallbackResult {
                    callback_ref,
                    data: CallbackData::Error {
                        message: format!("Error: {}", e),
                    },
                },
            };

            queue.lock().unwrap().push(callback_result);
        });

        0
    }
}

#[lua_function]
fn ollama_is_running(lua: gmod::lua::State) -> i32 {
    unsafe {
        let cache = get_running_cache();

        let (is_running, needs_update, first_check) = {
            if let Ok(cache_guard) = cache.lock() {
                let needs_update = cache_guard.last_check.elapsed() >= CACHE_DURATION;
                (cache_guard.is_running, needs_update, !cache_guard.first_check_done)
            } else {
                (false, true, true) // Default to false if we can't get the lock, and trigger update
            }
        };

        // If this is the very first check, do it synchronously to get accurate result
        if first_check {
            let client = get_client().clone();
            let config = get_config();
            let url = format!("{}/api/tags", config.base_url);
            let runtime = get_runtime();

            let actual_status = runtime.block_on(async {
                match client.get(&url).timeout(IS_RUNNING_TIMEOUT).send().await {
                    Ok(response) => response.status().is_success(),
                    Err(_) => false,
                }
            });

            // Update cache with first check result
            if let Ok(mut cache_guard) = cache.lock() {
                cache_guard.is_running = actual_status;
                cache_guard.last_check = Instant::now();
                cache_guard.first_check_done = true;
            }

            lua.push_boolean(actual_status);
            return 1;
        }

        // If cache is stale, trigger async update
        if needs_update {
            update_running_status_async();
        }

        lua.push_boolean(is_running);
        1
    }
}

#[lua_function]
fn process_callbacks(lua: gmod::lua::State) -> i32 {
    unsafe {
        let queue = get_callback_queue();
        let mut callbacks = queue.lock().unwrap();

        for callback_result in callbacks.drain(..) {
            let releases_ref = callback_result.releases_ref();
            let callback_ref = callback_result.callback_ref;

            if let CallbackData::Release = callback_result.data {
                lua.dereference(callback_ref);
                continue;
            }

            // Push error handler function that calls ErrorNoHaltWithStack
            lua.get_global(lua_string!("ErrorNoHaltWithStack"));
            let error_handler_index = lua.get_top();

            lua.from_reference(callback_ref);

            match callback_result.data {
                CallbackData::Release => {},
                CallbackData::Json(value) => {
                    lua.push_nil(); // No error
                    json_to_lua(lua, &value);
                    let _ = lua.pcall(2, 0, error_handler_index);
                },
                CallbackData::Chunk(value) => {
                    json_to_lua(lua, &value);
                    let _ = lua.pcall(1, 0, error_handler_index);
                },
                CallbackData::ListModels { models } => {
                    lua.push_nil(); // No error
                    lua.new_table();
                    for (i, model) in models.iter().enumerate() {
                        lua.push_integer((i + 1) as isize);
                        lua.new_table();

                        lua.push_string(&model.name);
                        lua.set_field(-2, lua_string!("name"));

                        lua.push_string(&model.modified_at);
                        lua.set_field(-2, lua_string!("modified_at"));

                        lua.push_number(model.size as f64);
                        lua.set_field(-2, lua_string!("size"));

                        lua.push_string(&model.digest);
                        lua.set_field(-2, lua_string!("digest"));

                        lua.set_table(-3);
                    }
                    let _ = lua.pcall(2, 0, error_handler_index);
                },
                CallbackData::GetModelInfo { license, modelfile, parameters, template } => {
                    lua.push_nil(); // No error
                    lua.new_table();
                    lua.push_string(&license);
                    lua.set_field(-2, lua_string!("license"));
                    lua.push_string(&modelfile);
                    lua.set_field(-2, lua_string!("modelfile"));
                    lua.push_string(&parameters);
                    lua.set_field(-2, lua_string!("parameters"));
                    lua.push_string(&template);
                    lua.set_field(-2, lua_string!("template"));
                    let _ = lua.pcall(2, 0, error_handler_index);
                },
                CallbackData::IsModelAvailable { is_available } => {
                    lua.push_nil(); // No error
                    lua.push_boolean(is_available);
                    let _ = lua.pcall(2, 0, error_handler_index);
                },
                CallbackData::Embeddings { model, embeddings } => {
                    lua.push_nil(); // No error
                    lua.new_table();
                    lua.push_string(&model);
                    lua.set_field(-2, lua_string!("model"));

                    // Create embeddings array
                    lua.new_table();
                    for (i, embedding) in embeddings.iter().enumerate() {
                        lua.push_integer((i + 1) as isize);
                        lua.new_table();
                        for (j, value) in embedding.iter().enumerate() {
                            lua.push_integer((j + 1) as isize);
                            lua.push_number(*value);
                            lua.set_table(-3);
                        }
                        lua.set_table(-3);
                    }
                    lua.set_field(-2, lua_string!("embeddings"));

                    let _ = lua.pcall(2, 0, error_handler_index);
                },
                CallbackData::GetRunningModels { models } => {
                    lua.push_nil(); // No error
                    lua.new_table();
                    for (i, model) in models.iter().enumerate() {
                        lua.push_integer((i + 1) as isize);
                        lua.new_table();

                        lua.push_string(&model.name);
                        lua.set_field(-2, lua_string!("name"));

                        lua.push_string(&model.model);
                        lua.set_field(-2, lua_string!("model"));

                        lua.push_number(model.size as f64);
                        lua.set_field(-2, lua_string!("size"));

                        lua.push_string(&model.digest);
                        lua.set_field(-2, lua_string!("digest"));

                        if let Some(expires_at) = &model.expires_at {
                            lua.push_string(expires_at);
                            lua.set_field(-2, lua_string!("expires_at"));
                        }

                        if let Some(size_vram) = model.size_vram {
                            lua.push_number(size_vram as f64);
                            lua.set_field(-2, lua_string!("size_vram"));
                        }

                        lua.set_table(-3);
                    }
                    let _ = lua.pcall(2, 0, error_handler_index);
                },
                CallbackData::Error { message } => {
                    lua.push_string(&message); // Error message
                    lua.push_nil();
                    let _ = lua.pcall(2, 0, error_handler_index);
                },
            }

            // Clean up error handler from stack
            lua.pop();

            if releases_ref {
                lua.dereference(callback_ref);
            }
        }

        0
    }
}

fn initialize_callback_processor(lua: gmod::lua::State) {
    unsafe {
        lua.get_global(lua_string!("hook"));
            lua.get_field(-1, lua_string!("Add"));
                lua.push_string("Think");
                lua.push_string("__OllamaCallbacks");
                lua.push_function(process_callbacks);
            lua.call(3, 0);
        lua.pop();
    }
}

fn finish_callback_processor(lua: gmod::lua::State) {
    unsafe {
        lua.get_global(lua_string!("hook"));
            lua.get_field(-1, lua_string!("Remove"));
                lua.push_string("Think");
                lua.push_string("__OllamaCallbacks");
            lua.call(2, 0);
        lua.pop();

        // Clear callback queue and dereference all Lua callbacks
        let ptr = std::ptr::addr_of_mut!(CALLBACK_QUEUE);
        if let Some(queue) = (*ptr).as_ref() {
            if let Ok(mut callbacks) = queue.lock() {
                for callback_result in callbacks.drain(..) {
                    if callback_result.releases_ref() {
                        lua.dereference(callback_result.callback_ref);
                    }
                }
            }
        }

    }
}

#[gmod13_open]
fn gmod13_open(lua: gmod::lua::State) -> i32 {
    unsafe {
        initialize_callback_processor(lua);

        // Create Ollama table
        lua.new_table();

        // Add functions to the Ollama table
        lua.push_function(ollama_set_config);
        lua.set_field(-2, lua_string!("SetConfig"));

        lua.push_function(ollama_generate);
        lua.set_field(-2, lua_string!("Generate"));

        lua.push_function(ollama_chat);
        lua.set_field(-2, lua_string!("Chat"));

        lua.push_function(ollama_list_models);
        lua.set_field(-2, lua_string!("ListModels"));

        lua.push_function(ollama_is_running);
        lua.set_field(-2, lua_string!("IsRunning"));

        lua.push_function(ollama_get_model_info);
        lua.set_field(-2, lua_string!("GetModelInfo"));

        lua.push_function(ollama_is_model_available);
        lua.set_field(-2, lua_string!("IsModelAvailable"));

        lua.push_function(ollama_generate_embeddings);
        lua.set_field(-2, lua_string!("GenerateEmbeddings"));

        lua.push_function(ollama_get_running_models);
        lua.set_field(-2, lua_string!("GetRunningModels"));

        lua.push_string(env!("CARGO_PKG_VERSION"));
        lua.set_field(-2, lua_string!("VERSION"));

        lua.push_string(option_env!("GITHUB_SHA").unwrap_or("dev"));
        lua.set_field(-2, lua_string!("COMMIT"));

        // Set the global Ollama table
        lua.set_global(lua_string!("Ollama"));

        0
    }
}

#[gmod13_close]
fn gmod13_close(lua: gmod::lua::State) -> i32 {
    finish_callback_processor(lua);

    unsafe {
        // Shut down the Tokio runtime: cancels in-flight tasks at their await
        // points and joins all worker threads, so no module code can still be
        // running when GMod unloads the DLL
        if let Some(runtime) = (*std::ptr::addr_of_mut!(RUNTIME)).take() {
            runtime.shutdown_timeout(Duration::from_secs(1));
        }

        *std::ptr::addr_of_mut!(CLIENT) = None;
        *std::ptr::addr_of_mut!(CALLBACK_QUEUE) = None;
        *std::ptr::addr_of_mut!(RUNNING_CACHE) = None;
        *std::ptr::addr_of_mut!(CONFIG) = None;

        0
    }
}
