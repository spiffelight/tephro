//! Python binding: one native class that forwards JSON to `mneme::api::call`. The typed,
//! friendly API lives in `pysrc/mneme/__init__.py`.

use std::path::PathBuf;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use mneme::{api, Config, Mneme};

#[pyclass(unsendable)]
struct Core {
    m: Option<Mneme>,
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pymethods]
impl Core {
    #[new]
    #[pyo3(signature = (vault, model, user_name = "User", assistant_name = "Assistant", watch = true))]
    fn new(vault: PathBuf, model: PathBuf, user_name: &str, assistant_name: &str, watch: bool) -> PyResult<Self> {
        std::fs::create_dir_all(&vault).map_err(err)?;
        let cfg = Config { log_user_name: user_name.into(), log_assistant_name: assistant_name.into(), ..Config::default() };
        let mut m = Mneme::open(&vault, api::embedder(&model), cfg).map_err(|e| err(format!("{e:#}")))?;
        if watch {
            // Without a watcher, edits made in an editor show up after the next open.
            let _ = m.watch();
        }
        Ok(Core { m: Some(m) })
    }

    /// Run one operation: `name` and a JSON object of arguments in, JSON out.
    fn call(&mut self, name: &str, args: &str) -> PyResult<String> {
        let m = self.m.as_mut().ok_or_else(|| err("this Memory is closed"))?;
        m.sync().map_err(|e| err(format!("{e:#}")))?;
        let a: serde_json::Value = serde_json::from_str(args).map_err(err)?;
        let v = api::call(m, name, &a).map_err(|e| err(format!("{e:#}")))?;
        Ok(v.to_string())
    }

    /// Write buffered chat turns, persist the index and release the vault lock.
    fn close(&mut self) {
        self.m = None; // Drop flushes the log and checkpoints.
    }
}

#[pymodule]
fn _mneme(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add("INSTRUCTIONS", api::INSTRUCTIONS)?;
    Ok(())
}
