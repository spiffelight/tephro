//! Python binding: thread-safe native class that releases the GIL while running
//! `tephro::api::call`. The typed, ergonomic API lives in `pysrc/tephro/__init__.py`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use tephro::embed::Embedder;
use tephro::{api, Config, Tephro};

fn shared_embedder(model: &PathBuf) -> Box<dyn Embedder> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<dyn Embedder>>>> = OnceLock::new();
    let key = std::fs::canonicalize(model).unwrap_or_else(|_| model.clone());
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    let arc = guard.entry(key).or_insert_with(|| api::embedder_arc(model)).clone();
    Box::new(arc)
}

fn shared_ember_cross(
    weights: &PathBuf,
    model: &PathBuf,
    vocab: Option<Arc<tephro::embed::QuantizedVocab>>,
) -> Result<Arc<tephro::ember_cross::EmberCross>, String> {
    if !weights.exists() {
        return Err(format!("ember-cross weights not found: {}", weights.display()));
    }
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, PathBuf), Arc<tephro::ember_cross::EmberCross>>>> = OnceLock::new();
    let wk = std::fs::canonicalize(weights).unwrap_or_else(|_| weights.clone());
    let mk = std::fs::canonicalize(model).unwrap_or_else(|_| model.clone());
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    let arc = guard
        .entry((wk, mk))
        .or_insert_with(|| Arc::new(tephro::ember_cross::EmberCross::load_with_vocab(weights, model, vocab)))
        .clone();
    Ok(arc)
}

fn shared_neural_cross(weights: &PathBuf) -> Result<Arc<tephro::neural_cross::NeuralCross>, String> {
    if !weights.exists() {
        return Err(format!("neural-cross weights not found: {}", weights.display()));
    }
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<tephro::neural_cross::NeuralCross>>>> = OnceLock::new();
    let wk = std::fs::canonicalize(weights).unwrap_or_else(|_| weights.clone());
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    if let Some(arc) = guard.get(&wk) {
        return Ok(Arc::clone(arc));
    }
    let nc = tephro::neural_cross::NeuralCross::load(weights).map_err(|e| format!("{e:#}"))?;
    let arc = Arc::new(nc);
    guard.insert(wk, Arc::clone(&arc));
    Ok(arc)
}

#[pyclass]
struct Core {
    m: Mutex<Option<Tephro>>,
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pymethods]
impl Core {
    #[new]
    #[pyo3(signature = (vault, model, user_name = "User", assistant_name = "Assistant", watch = true, obsidian = None, tephro_folder = "Tephro", config_json = None, ember_cross = None, ember_cross_alpha = 0.25, neural_cross = None, neural_cross_alpha = 0.65, neural_cross_top_n = 32))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        vault: Option<PathBuf>,
        model: PathBuf,
        user_name: &str,
        assistant_name: &str,
        watch: bool,
        obsidian: Option<bool>,
        tephro_folder: &str,
        config_json: Option<&str>,
        ember_cross: Option<PathBuf>,
        ember_cross_alpha: f32,
        neural_cross: Option<PathBuf>,
        neural_cross_alpha: f32,
        neural_cross_top_n: usize,
    ) -> PyResult<Self> {
        let user = user_name.to_string();
        let assistant = assistant_name.to_string();
        let folder = tephro_folder.to_string();
        let cfg_raw = config_json.map(str::to_string);
        let m = py
            .allow_threads(move || -> Result<Tephro, String> {
                let mut cfg = Config {
                    log_user_name: user,
                    log_assistant_name: assistant,
                    obsidian,
                    tephro_folder: folder,
                    ..Config::default()
                };
                if let Some(raw) = cfg_raw {
                    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                    cfg.apply_json(&val).map_err(|e| format!("{e:#}"))?;
                }
                let emb = shared_embedder(&model);
                let qvocab = emb.quantized_vocab();
                let mut mem = match vault {
                    Some(v) if v.as_os_str() != ":memory:" => {
                        std::fs::create_dir_all(&v).map_err(|e| e.to_string())?;
                        let mut m = Tephro::open(&v, emb, cfg).map_err(|e| format!("{e:#}"))?;
                        if watch {
                            let _ = m.watch();
                        }
                        m
                    }
                    _ => Tephro::new(emb, cfg),
                };
                let cross_path = ember_cross.or_else(|| std::env::var_os("TEPHRO_EMBER_CROSS").map(PathBuf::from));
                if let Some(wp) = cross_path {
                    let cx = shared_ember_cross(&wp, &model, qvocab)?;
                    mem.set_ember_cross(cx, ember_cross_alpha);
                }
                let neural_path = neural_cross.or_else(|| std::env::var_os("TEPHRO_NEURAL_CROSS").map(PathBuf::from));
                if let Some(np) = neural_path {
                    let nc = shared_neural_cross(&np)?;
                    mem.set_neural_cross(nc, neural_cross_alpha, neural_cross_top_n);
                }
                Ok(mem)
            })
            .map_err(err)?;
        Ok(Core { m: Mutex::new(Some(m)) })
    }

    /// Run one operation: `name` and a JSON object of arguments in, JSON out.
    /// Releases the Python GIL so concurrent Python threads do not block on Rust work.
    fn call(&self, py: Python<'_>, name: &str, args: &str) -> PyResult<String> {
        let op = name.to_string();
        let raw = args.to_string();
        py.allow_threads(move || -> Result<String, String> {
            let a: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            let mut guard = self.m.lock().map_err(|_| "Memory lock poisoned".to_string())?;
            let m = guard.as_mut().ok_or_else(|| "this Memory is closed".to_string())?;
            m.sync().map_err(|e| format!("{e:#}"))?;
            let v = api::call(m, &op, &a).map_err(|e| format!("{e:#}"))?;
            Ok(v.to_string())
        })
        .map_err(err)
    }

    /// Write buffered chat turns, persist the index and release the vault lock.
    fn close(&self, py: Python<'_>) {
        py.allow_threads(|| {
            if let Ok(mut guard) = self.m.lock() {
                *guard = None; // Drop flushes the log and checkpoints.
            }
        });
    }
}

/// Research harness only. All arguments are caller-owned, with no vault access.
#[pyfunction]
fn _pack(turns: Vec<(usize, usize, usize, bool, f64, usize)>, budget: usize) -> Option<Vec<(usize, String)>> {
    use tephro::memory::pack::{select, Turn};
    let turns: Vec<_> = turns.into_iter()
        .map(|(session, ordinal, rank, boundary, relevance, bytes)| Turn { session, ordinal, rank, boundary, relevance, bytes })
        .collect();
    select(&turns, budget).map(|picks| picks.into_iter().map(|(i, why)| (i, format!("{why:?}"))).collect())
}

#[pymodule]
fn _tephro(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_pack, m)?)?;
    m.add_class::<Core>()?;
    m.add("INSTRUCTIONS", api::INSTRUCTIONS)?;
    Ok(())
}
