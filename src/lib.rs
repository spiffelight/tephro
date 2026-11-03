//! Mneme: a local memory layer that returns the memory the user means, keeps it current,
//! forgets for real, and says so when nothing relevant exists.
//!
//! Design: ARCHITECTURE.md (v0.4). This crate is the v1 core: no trained models, exact
//! vector scan, BM25, alias matching, time spans and a fitted listwise decision with NONE.

pub mod alias;
pub mod api;
#[cfg(feature = "transformer")]
pub mod bert;
pub mod bm25;
pub mod decision;
pub mod embed;
pub mod experimental;
pub mod index;
pub mod juliette;
pub mod memory;
pub mod note;
pub mod obsidian;
pub mod reclog;
pub mod store;
pub mod text;
pub mod timeparse;

pub use decision::DecisionParams;
pub use embed::{Embedder, HashEmbedder, StaticEmbedder};
pub use experimental::ExperimentConfig;
pub use memory::{
    Candidate, Config, Explained, Feedback, Filters, Forgotten, Mneme, NewNote, OpenReport, QueryOpts, Recall, RecallItem,
    RefitReport, Relation, Remembered, Role, Similar, Status, SyncReport, Turn,
};
pub use note::{Note, NoteType, Slot, Source, TimeSpan};

