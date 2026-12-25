//! Tephro: a fast, local long-term memory engine that returns the memory the user means,
//! keeps facts current, forgets provably across all derived stores, and abstains when
//! nothing relevant exists.

pub mod alias;
pub mod api;
#[cfg(feature = "transformer")]
pub mod bert;
pub mod bm25;
mod compute;
pub mod decision;
pub mod embed;
pub mod ember_cross;
pub mod import;
pub mod index;
pub mod memory;
pub mod neural_cross;
pub mod note;
pub mod obsidian;
pub mod prism;
pub mod reader;
pub mod reclog;
pub mod search;
pub mod store;
pub mod text;
pub mod timeparse;

pub use decision::DecisionParams;
pub use embed::{Embedder, HashEmbedder, StaticEmbedder};
pub use memory::{
    Candidate, CheckpointReport, Config, ConsolidateAction, ConsolidateKind, ConsolidateOpts, ConsolidateReport,
    Explained, Feedback, Filters, Forgotten, LinkedNote, NewNote, OpenReport, QueryOpts, Recall, RecallItem,
    RefitReport, Relation, Remembered, Role, Similar, Stats, Status, SyncReport, Tephro, Turn, UndoReport,
};
pub use note::{Note, NoteLifecycle, NoteType, Slot, Source, TimeSpan};
pub use prism::{Prism, PrismSession, PrismTurn};
pub use reader::{plan_question, ConversationReader, DialogueRow, PreparedContext, QueryPlan};

#[cfg(test)]
mod send_sync_check {
    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn tephro_is_send_and_sync() {
        assert_send_sync::<crate::Tephro>();
    }
}
