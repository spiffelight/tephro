//! Model-free in-memory search. Use one index per collection and trust boundary.
//! The host supplies scope independently of the untrusted query. Locators are
//! opaque to the index. Recheck the revision before resolving external content.
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Visibility {
    Collection,
    Witnesses(BTreeSet<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub id: String,
    pub revision: u64,
    pub text: String,
    pub locator: Option<String>,
    pub visibility: Visibility,
    pub tags: BTreeSet<String>,
    pub time: Option<i64>,
}

impl Record {
    pub fn new(id: impl Into<String>, revision: u64, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            revision,
            text: text.into(),
            locator: None,
            visibility: Visibility::Collection,
            tags: BTreeSet::new(),
            time: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    Upsert(Record),
    Remove { id: String, revision: u64 },
}

impl Change {
    fn key(&self) -> (&str, u64) {
        match self {
            Self::Upsert(r) => (&r.id, r.revision),
            Self::Remove { id, revision } => (id, *revision),
        }
    }
}

pub struct Scope<'a> {
    pub collection: &'a str,
    pub witness: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Ids,
    Ranges,
}

pub struct Search<'a> {
    pub text: &'a str,
    pub tag: Option<&'a str>,
    pub time: Option<Range<i64>>,
    pub limit: usize,
    pub candidates: usize,
    pub projection: Projection,
}

impl<'a> Search<'a> {
    pub fn new(text: &'a str) -> Self {
        Self {
            text,
            tag: None,
            time: None,
            limit: 10,
            candidates: 1024,
            projection: Projection::Ids,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Hit {
    pub id: String,
    pub revision: u64,
    pub score: usize,
    pub locator: Option<String>,
    /// Half-open UTF-8 byte ranges in the indexed field.
    pub matches: Vec<Range<usize>>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Page {
    pub hits: Vec<Hit>,
    /// Another eligible candidate existed beyond the scoring budget.
    pub candidate_limit_reached: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    Denied,
    RevisionConflict,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

type Terms = BTreeMap<String, Vec<Range<usize>>>;

fn analyze(text: &str) -> Terms {
    let mut terms = Terms::new();
    let mut start = 0;
    for (i, c) in text
        .char_indices()
        .chain(std::iter::once((text.len(), ' ')))
    {
        if c.is_alphanumeric() {
            continue;
        }
        if i > start {
            terms
                .entry(text[start..i].to_lowercase())
                .or_default()
                .push(start..i);
        }
        start = i + c.len_utf8();
    }
    terms
}

struct Entry {
    change: Change,
    terms: Terms,
}

/// Postings are ordered by external ID, so a bounded scan is independent of
/// insertion order. Rows are private and a tombstone contains no indexed text.
pub struct Index {
    collection: String,
    slots: BTreeMap<Arc<str>, usize>,
    rows: Vec<Entry>,
    postings: BTreeMap<String, BTreeSet<Arc<str>>>,
}

fn valid_key(key: &str) -> bool {
    !key.trim().is_empty() && key.len() <= 4096
}

impl Index {
    pub fn new(collection: &str) -> Result<Self, Error> {
        if !valid_key(collection) {
            return Err(Error::InvalidInput);
        }
        Ok(Self {
            collection: collection.into(),
            slots: BTreeMap::new(),
            rows: Vec::new(),
            postings: BTreeMap::new(),
        })
    }

    /// Validate the complete batch before publication. Returns the number of
    /// distinct keys advanced. Replays and stale writes do not advance a key.
    pub fn apply(&mut self, batch: &[Change]) -> Result<usize, Error> {
        let mut pending = BTreeMap::<&str, &Change>::new();
        for change in batch {
            let (id, rev) = change.key();
            if !valid_key(id) {
                return Err(Error::InvalidInput);
            }
            if let Change::Upsert(r) = change {
                if r.text.len() > 1 << 20
                    || r.tags.len() > 128
                    || !r.tags.iter().all(|s| valid_key(s))
                    || r.locator.as_ref().is_some_and(|s| !valid_key(s))
                    || matches!(&r.visibility, Visibility::Witnesses(w) if w.len()>1024 || !w.iter().all(|s|valid_key(s)))
                {
                    return Err(Error::InvalidInput);
                }
            }
            let previous = pending
                .get(id)
                .copied()
                .or_else(|| self.slots.get(id).map(|&i| &self.rows[i].change));
            if let Some(old) = previous {
                if rev == old.key().1 && old != change {
                    return Err(Error::RevisionConflict);
                }
                if rev <= old.key().1 {
                    continue;
                }
            }
            pending.insert(id, change);
        }
        let count = pending.len();
        for (id, change) in pending {
            let key: Arc<str> = Arc::from(id);
            let terms = match change {
                Change::Upsert(r) => analyze(&r.text),
                Change::Remove { .. } => Terms::new(),
            };
            let row = Entry {
                change: change.clone(),
                terms,
            };
            if let Some(&slot) = self.slots.get(id) {
                for term in self.rows[slot].terms.keys() {
                    let posting = self.postings.get_mut(term).unwrap();
                    posting.remove(id);
                    if posting.is_empty() {
                        self.postings.remove(term);
                    }
                }
                self.rows[slot] = row;
            } else {
                self.slots.insert(key.clone(), self.rows.len());
                self.rows.push(row);
            }
            for term in self.rows[self.slots[id]].terms.keys() {
                self.postings
                    .entry(term.clone())
                    .or_default()
                    .insert(key.clone());
            }
        }
        Ok(count)
    }

    pub fn search(&self, scope: &Scope<'_>, query: &Search<'_>) -> Result<Page, Error> {
        if self.collection != scope.collection || scope.witness.is_some_and(|w| !valid_key(w)) {
            return Err(Error::Denied);
        }
        if query.text.len() > 4096
            || query.candidates == 0
            || query.limit == 0
            || query.time.as_ref().is_some_and(Range::is_empty)
        {
            return Err(Error::InvalidInput);
        }
        let terms = analyze(query.text);
        if terms.is_empty() && query.tag.is_none() && query.time.is_none() {
            return Err(Error::InvalidInput);
        }
        let mut seen = BTreeSet::new();
        let mut ranked = Vec::new();
        let mut truncated = false;
        let mut admit = |key: &Arc<str>| {
            let slot = self.slots[key];
            let entry = &self.rows[slot];
            let Change::Upsert(record) = &entry.change else {
                return true;
            };
            if let Visibility::Witnesses(w) = &record.visibility {
                if !scope.witness.is_some_and(|id| w.contains(id)) {
                    return true;
                }
            }
            if query.tag.is_some_and(|tag| !record.tags.contains(tag))
                || query
                    .time
                    .as_ref()
                    .is_some_and(|range| !record.time.is_some_and(|t| range.contains(&t)))
                || !seen.insert(slot)
            {
                return true;
            }
            if ranked.len() == query.candidates {
                return false;
            }
            ranked.push((score(&terms, &entry.terms), record, &entry.terms));
            true
        };
        if terms.is_empty() {
            truncated = !self.slots.keys().all(admit);
        } else {
            for term in terms.keys() {
                if let Some(ids) = self.postings.get(term) {
                    if !ids.iter().all(&mut admit) {
                        truncated = true;
                        break;
                    }
                }
            }
        }
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
        let hits = ranked
            .into_iter()
            .take(query.limit)
            .map(|(score, record, doc)| project(query.projection, record, score, &terms, doc))
            .collect();
        Ok(Page {
            hits,
            candidate_limit_reached: truncated,
        })
    }
}

// Distinct query concepts. No collection-wide statistics from hidden records.
fn score(query: &Terms, doc: &Terms) -> usize {
    query.keys().filter(|term| doc.contains_key(*term)).count()
}

fn project(
    projection: Projection,
    record: &Record,
    score: usize,
    query: &Terms,
    doc: &Terms,
) -> Hit {
    let mut hit = Hit {
        id: record.id.clone(),
        revision: record.revision,
        score,
        locator: None,
        matches: Vec::new(),
    };
    if projection == Projection::Ranges {
        hit.locator = record.locator.clone();
        for term in query.keys() {
            if let Some(ranges) = doc.get(term) {
                hit.matches.extend_from_slice(ranges);
            }
        }
        hit.matches.sort_unstable_by_key(|r| r.start);
    }
    hit
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCOPE: Scope = Scope {
        collection: "one",
        witness: None,
    };

    #[test]
    fn revisions_and_atomic_failure() {
        let mut index = Index::new("one").unwrap();
        let first = Change::Upsert(Record::new("a", 1, "rain"));
        assert_eq!(index.apply(std::slice::from_ref(&first)), Ok(1));
        assert_eq!(index.apply(std::slice::from_ref(&first)), Ok(0));
        let conflict = [
            Change::Upsert(Record::new("b", 1, "rain")),
            Change::Upsert(Record::new("a", 1, "ice")),
        ];
        assert_eq!(index.apply(&conflict), Err(Error::RevisionConflict));
        let q = Search::new("rain");
        assert_eq!(index.search(&SCOPE, &q).unwrap().hits.len(), 1);
        index
            .apply(&[Change::Upsert(Record::new("a", 2, "snow"))])
            .unwrap();
        assert!(index.search(&SCOPE, &q).unwrap().hits.is_empty());
        index
            .apply(&[Change::Remove {
                id: "a".into(),
                revision: 3,
            }])
            .unwrap();
        assert_eq!(index.apply(&[first]), Ok(0));
        assert!(index.postings.is_empty());
        assert!(index.search(&SCOPE, &q).unwrap().hits.is_empty());
        assert!(index
            .search(&SCOPE, &Search::new("snow"))
            .unwrap()
            .hits
            .is_empty());
    }

    #[test]
    fn filters_precede_budget_and_projection() {
        let mut index = Index::new("one").unwrap();
        for id in ["z", "b", "a", "c"] {
            let mut r = Record::new(id, 7, "🎵 Älg älg");
            r.time = Some(if id == "b" { 10 } else { 9 });
            r.tags.insert("forest".into());
            r.locator = Some("host".into());
            if id == "a" {
                r.visibility = Visibility::Witnesses(["Kai".into()].into());
            }
            index.apply(&[Change::Upsert(r)]).unwrap();
        }
        let mut q = Search::new("älg");
        q.tag = Some("forest");
        q.time = Some(0..10);
        q.candidates = 1;
        assert_eq!(
            index.search(
                &Scope {
                    collection: "two",
                    witness: None
                },
                &q
            ),
            Err(Error::Denied)
        );
        let page = index.search(&SCOPE, &q).unwrap();
        assert!(page.candidate_limit_reached);
        assert_eq!(page.hits[0].id, "c");
        assert!(page.hits[0].matches.is_empty() && page.hits[0].locator.is_none());
        q.projection = Projection::Ranges;
        q.candidates = 2;
        let page = index.search(&SCOPE, &q).unwrap();
        assert!(!page.candidate_limit_reached);
        assert_eq!(page.hits[0].matches, vec![5..9, 10..14]);
        assert_eq!(page.hits[1].id, "z");
        q.text = "";
        q.tag = Some("sea");
        assert!(index.search(&SCOPE, &q).unwrap().hits.is_empty());
    }
}
