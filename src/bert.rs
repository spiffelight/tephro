//! Small transformer embedders (bge-small, MiniLM) on CPU through candle.
//! Used where static embeddings miss: they are ~100x slower per text, so passages are
//! embedded in batches at index build and queries one turn at a time.

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};

use crate::embed::{l2_normalize, Embedder, WordPiece};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The [CLS] token (bge).
    Cls,
    /// Mean over tokens, masked (sentence-transformers MiniLM).
    Mean,
}

pub struct TransformerEmbedder {
    wp: WordPiece,
    model: BertModel,
    device: Device,
    dim: usize,
    pooling: Pooling,
    query_prefix: String,
    label: String,
    cls: u32,
    sep: u32,
    max_len: usize,
    batch: usize,
}

impl TransformerEmbedder {
    pub fn load(dir: &Path, pooling: Pooling, query_prefix: &str) -> Result<Self> {
        let config: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let wp = WordPiece::load(&dir.join("tokenizer.json"))?;
        let device = Device::Cpu;
        // SAFETY: the weights file is read-only for the lifetime of the process.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &device)? };
        let model = BertModel::load(vb, &config)?;
        let dim = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(dir.join("config.json"))?)?["hidden_size"]
            .as_u64()
            .context("hidden_size")? as usize;
        let base = dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "bert".into());
        Ok(Self {
            cls: wp.id("[CLS]").context("[CLS] missing")?,
            sep: wp.id("[SEP]").context("[SEP] missing")?,
            wp,
            model,
            device,
            dim,
            pooling,
            query_prefix: query_prefix.to_string(),
            label: format!("bert-{base}-{dim}-{pooling:?}"),
            max_len: 512,
            batch: 16,
        })
    }

    /// Pick pooling and query prefix from the model directory name: bge uses [CLS] and a
    /// retrieval instruction on queries; MiniLM uses mean pooling and no prefix.
    pub fn load_auto(dir: &Path) -> Result<Self> {
        let name = dir.file_name().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        if name.contains("bge") {
            Self::load(dir, Pooling::Cls, "Represent this sentence for searching relevant passages: ")
        } else {
            Self::load(dir, Pooling::Mean, "")
        }
    }

    fn encode(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let ids: Vec<Vec<u32>> = texts
            .iter()
            .map(|t| {
                let mut v = vec![self.cls];
                v.extend(self.wp.tokenize(t, self.max_len - 2, true));
                v.push(self.sep);
                v
            })
            .collect();
        // Batch texts of similar length together to limit padding.
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by_key(|i| ids[*i].len());
        let mut out = vec![Vec::new(); ids.len()];
        for chunk in order.chunks(self.batch) {
            let len = chunk.iter().map(|i| ids[*i].len()).max().unwrap_or(2);
            let mut flat = Vec::with_capacity(chunk.len() * len);
            let mut mask = Vec::with_capacity(chunk.len() * len);
            for i in chunk {
                let row = &ids[*i];
                flat.extend_from_slice(row);
                flat.extend(std::iter::repeat_n(0u32, len - row.len()));
                mask.extend(std::iter::repeat_n(1u32, row.len()));
                mask.extend(std::iter::repeat_n(0u32, len - row.len()));
            }
            let input = Tensor::from_vec(flat, (chunk.len(), len), &self.device)?;
            let mask = Tensor::from_vec(mask, (chunk.len(), len), &self.device)?;
            let types = input.zeros_like()?;
            let hidden = self.model.forward(&input, &types, Some(&mask))?;
            let pooled = match self.pooling {
                Pooling::Cls => hidden.i((.., 0, ..))?,
                Pooling::Mean => {
                    let m = mask.to_dtype(DType::F32)?.unsqueeze(2)?;
                    let sum = hidden.broadcast_mul(&m)?.sum(1)?;
                    sum.broadcast_div(&m.sum(1)?)?
                }
            };
            for (row, i) in pooled.to_vec2::<f32>()?.into_iter().zip(chunk) {
                let mut v = row;
                l2_normalize(&mut v);
                out[*i] = v;
            }
        }
        Ok(out)
    }

    fn encode_or_zero(&self, texts: &[String]) -> Vec<Vec<f32>> {
        self.encode(texts).unwrap_or_else(|e| {
            eprintln!("transformer embedder failed: {e:#}");
            vec![vec![0.0; self.dim]; texts.len()]
        })
    }
}

impl Embedder for TransformerEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        self.encode_or_zero(&[text.to_string()]).pop().unwrap_or_default()
    }

    fn embed_query(&self, text: &str) -> Vec<f32> {
        self.encode_or_zero(&[format!("{}{}", self.query_prefix, text)]).pop().unwrap_or_default()
    }

    fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        self.encode_or_zero(texts)
    }

    fn embed_queries(&self, texts: &[String]) -> Vec<Vec<f32>> {
        let prefixed: Vec<String> = texts.iter().map(|t| format!("{}{}", self.query_prefix, t)).collect();
        self.encode_or_zero(&prefixed)
    }

    fn slow(&self) -> bool {
        true
    }

    fn name(&self) -> String {
        self.label.clone()
    }
}
