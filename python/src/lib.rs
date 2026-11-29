//! Python binding: thread-safe native class that releases the GIL while running
//! `tephro::api::call`. The typed, ergonomic API lives in `pysrc/tephro/__init__.py`.

use std::path::PathBuf;
use std::sync::Mutex;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use tephro::{api, Config, Tephro};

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
    #[pyo3(signature = (vault, model, user_name = "User", assistant_name = "Assistant", watch = true, obsidian = None, tephro_folder = "Tephro", config_json = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        vault: PathBuf,
        model: PathBuf,
        user_name: &str,
        assistant_name: &str,
        watch: bool,
        obsidian: Option<bool>,
        tephro_folder: &str,
        config_json: Option<&str>,
    ) -> PyResult<Self> {
        let user = user_name.to_string();
        let assistant = assistant_name.to_string();
        let folder = tephro_folder.to_string();
        let cfg_raw = config_json.map(str::to_string);
        let m = py
            .allow_threads(move || -> Result<Tephro, String> {
                std::fs::create_dir_all(&vault).map_err(|e| e.to_string())?;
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
                let mut m = Tephro::open(&vault, api::embedder(&model), cfg).map_err(|e| format!("{e:#}"))?;
                if watch {
                    let _ = m.watch();
                }
                Ok(m)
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

#[pymodule]
fn _tephro(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add("INSTRUCTIONS", api::INSTRUCTIONS)?;
    Ok(())
}
