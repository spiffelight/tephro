use std::collections::HashMap;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::index::{Bits, TopK};
use crate::text;

const K1: f32 = 1.2;
const B: f32 = 0.75;
/// Posting-block granularity for Block-Max upper-bound pruning.
const BM_BLOCK: usize = 128;
/// Relative BM25 weight when matching via morphological `~stem` fallback rather than exact surface word.
const STEM_WEIGHT: f32 = 0.78;

/// (term, count) pairs for a passage's words, in first-seen order.
pub fn term_counts(words: &[String]) -> Vec<(String, u16)> {
    term_counts_with_stems(words, false)
}

/// (term, count) pairs for a passage's words; when `include_stems` is true, also emits
/// `"~" + stem(w)` entries for words whose stem differs from the surface form.
pub fn term_counts_with_stems(words: &[String], include_stems: bool) -> Vec<(String, u16)> {
    let mut idx: HashMap<String, usize> = HashMap::new();
    let mut out: Vec<(String, u16)> = Vec::new();
    let mut bump = |tok: String| match idx.get(&tok) {
        Some(&i) => out[i].1 = out[i].1.saturating_add(1),
        None => {
            idx.insert(tok.clone(), out.len());
            out.push((tok, 1));
        }
    };
    for w in words {
        bump(w.clone());
        if include_stems {
            let st = text::stem(w);
            if st != *w {
                bump(format!("~{st}"));
            }
        }
    }
    out
}

/// Extract `(surface_token_count, term_counts)` for a raw passage string: when `include_stems`
/// is true, also indexes joined hyphenated compounds (`de-stress` -> `destress`), code identifier
/// sub-parts (`refreshAuthToken` / `refresh_auth_token`), and `~stem` variants without inflating
/// the passage's `doc_len` token count.
pub fn passage_term_counts(passage: &str, include_stems: bool) -> (u32, Vec<(String, u16)>) {
    let mut words = text::words(passage);
    let doc_tokens = words.len() as u32;
    if include_stems {
        words.extend(text::hyphen_compounds(passage));
        words.extend(text::identifier_parts(passage));
    }
    (doc_tokens, term_counts_with_stems(&words, include_stems))
}

/// Per-block summary (`max_tf`, `min_doc_len`) for exact Block-Max upper bounds.
#[derive(Clone, Copy, Debug, Default)]
struct BlockSummary {
    max_tf: u16,
    min_dl: u32,
}

/// Reusable generation-stamped sparse accumulator scratchpad: zero heap allocations and
/// zero full-vault `memset`s per query.
#[allow(dead_code)]
#[derive(Default)]
struct Scratch {
    // Term id -> (number of postings already packed, membership bitmap).
    dense: HashMap<u32, (usize, Vec<u64>)>,
    gen: u32,
    word_gen: u32,
    /// Per row: `(last_gen, partial_score)`.
    acc: Vec<(u32, f32)>,
    /// Per row: `word_gen` when matched by the exact surface form of the current query word,
    /// preventing `~stem` from double-counting exact matches.
    exact_hit: Vec<u32>,
    /// Per 128-row doc-id range: `last_gen` when any row in that range was touched.
    doc_block_gen: Vec<u32>,
    touched: Vec<u32>,
}

/// In-memory BM25 over passages with generation-stamped sparse accumulators, exact
/// Block-Max upper-bound pruning, and optional dual exact+stemmed matching.
pub struct Bm25 {
    terms: HashMap<String, u32>,
    // Row, frequency, passage length. Use the existing alignment padding
    // to avoid a random length lookup per hit. MAX escapes to the full u32.
    // The disk representation remains (row, frequency) plus the length table.
    postings: Vec<Vec<(u32, u16, u16)>>,
    blocks: Vec<Vec<BlockSummary>>,
    term_max_tf: Vec<u16>,
    term_min_dl: Vec<u32>,
    doc_len: Vec<u32>,
    total_len: u64,
    scratch: Mutex<Scratch>,
}

impl Default for Bm25 {
    fn default() -> Self {
        Self {
            terms: HashMap::new(),
            postings: Vec::new(),
            blocks: Vec::new(),
            term_max_tf: Vec::new(),
            term_min_dl: Vec::new(),
            doc_len: Vec::new(),
            total_len: 0,
            scratch: Mutex::new(Scratch::default()),
        }
    }
}

#[inline]
fn bm25_tf_norm(tf: f32, dl: f32, avg: f32) -> f32 {
    if avg <= 0.0 {
        return 0.0;
    }
    tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * dl / avg))
}

impl Bm25 {
    // The top three overlap counts can be computed without a quadratic
    // counter. Return only if those buckets suffice, preserving row-order ties.
    #[cfg(feature = "ivf-pq")]
    fn frequent<const N: usize>(lists: &[&Vec<u64>], k: usize, mask: &Bits) -> Option<Vec<(u32, f32)>> {
        let lists: [&Vec<u64>; N] = lists.try_into().ok()?;
        let mut buckets: [Vec<u32>; 3] = Default::default();
        for w in 0..lists[0].len() {
            let mut all = !mask.word(w);
            let mut one = 0u64;
            let mut two = 0u64;
            for list in lists {
                let hit = list[w];
                two = (two & hit) | (one & !hit);
                one = (one & hit) | (all & !hit);
                all &= hit;
            }
            for (bucket, mut bits) in buckets.iter_mut().zip([all, one, two]) {
                while bits != 0 && bucket.len() < k {
                    bucket.push((64 * w) as u32 + bits.trailing_zeros());
                    bits &= bits - 1;
                }
            }
            if buckets[0].len() == k {
                break;
            }
        }
        if buckets.iter().map(Vec::len).sum::<usize>() < k {
            return None;
        }
        Some(
            buckets
                .into_iter()
                .enumerate()
                .flat_map(|(misses, ids)| ids.into_iter().map(move |id| (id, (N - misses) as f32)))
                .take(k)
                .collect(),
        )
    }

    /// Opt-in candidate generator for short, common attribute lists. Count
    /// distinct literal matches across 64 passages at once. Sparse or long
    /// queries use normal BM25. Postings append only, deletions use the mask.
    pub(crate) fn coverage(&self, query: &[String], k: usize, mask: &Bits) -> Option<Vec<(u32, f32)>> {
        let n = self.doc_len.len();
        if n < 4096 || !(2..=8).contains(&query.len()) { return None; }
        let mut ids = Vec::new();
        for token in query {
            let &id = self.terms.get(token)?;
            if self.postings[id as usize].len() < n / 64 { return None; }
            if !ids.contains(&id) { ids.push(id); }
        }
        let words = n.div_ceil(64);
        let capacity = (8 * 1024 * 1024 / (words * 8)).min(128);
        if ids.len() < 2 || ids.len() > capacity { return None; }
        let mut scratch = self.scratch.lock().unwrap();
        let cache = &mut scratch.dense;
        if cache.len() + ids.iter().filter(|id| !cache.contains_key(*id)).count() > capacity {
            cache.retain(|id, _| ids.contains(id));
        }
        for &id in &ids {
            let postings = &self.postings[id as usize];
            let (done, bits) = cache.entry(id).or_default();
            if bits.len() < words {
                bits.reserve_exact(words - bits.len());
                bits.resize(words, 0);
            }
            for &(row, _, _) in &postings[*done..] {
                bits[row as usize / 64] |= 1 << (row % 64);
            }
            *done = postings.len();
        }
        let lists: Vec<_> = ids.iter().map(|id| &cache[id].1).collect();
        #[cfg(feature = "ivf-pq")]
        if let Some(rows) = match ids.len() {
            4 => Self::frequent::<4>(&lists, k, mask),
            5 => Self::frequent::<5>(&lists, k, mask),
            6 => Self::frequent::<6>(&lists, k, mask),
            7 => Self::frequent::<7>(&lists, k, mask),
            8 => Self::frequent::<8>(&lists, k, mask),
            _ => None,
        } { return Some(rows); }
        let mut buckets: [Vec<u32>; 9] = Default::default();
        let mut floor = 1;
        for w in 0..words {
            // at_least[j] marks rows matching j or more of the terms so far.
            let mut at_least = [0u64; 9];
            at_least[0] = !mask.word(w);
            for (i, bits) in lists.iter().enumerate() {
                for j in (1..=i+1).rev() {
                    at_least[j] |= at_least[j-1] & bits[w];
                }
            }
            let mut higher = 0;
            for j in (floor..=ids.len()).rev() {
                let mut hits = at_least[j] & !higher;
                higher = at_least[j];
                while hits != 0 && buckets[j].len() < k {
                    buckets[j].push((64*w) as u32 + hits.trailing_zeros());
                    hits &= hits - 1;
                }
                if buckets[j].len() == k { floor = j; break; }
            }
            if floor == ids.len() { break; }
        }
        Some(buckets.into_iter().enumerate().rev()
            .flat_map(|(j, rows)| rows.into_iter().map(move |row| (row, j as f32))).take(k).collect())
    }

    /// Add the next row (exact tokens only). Rows must be added in order.
    pub fn add(&mut self, row: u32, words: &[String]) {
        self.add_with_stems(row, words, false);
    }

    /// Add the next row, optionally indexing morphological `~stem` tokens alongside surface words.
    pub fn add_with_stems(&mut self, row: u32, words: &[String], include_stems: bool) {
        let counts = term_counts_with_stems(words, include_stems);
        self.add_counts(row, &counts, words.len() as u32);
    }

    /// Add the next row directly from raw passage text (indexes hyphen compounds + stems when enabled).
    pub fn add_passage(&mut self, row: u32, passage: &str, include_stems: bool) {
        let (tokens, counts) = passage_term_counts(passage, include_stems);
        self.add_counts(row, &counts, tokens);
    }

    /// Add the next row from precomputed (term, count) pairs and its surface token count.
    pub fn add_counts(&mut self, row: u32, counts: &[(String, u16)], tokens: u32) {
        assert_eq!(row as usize, self.doc_len.len(), "rows must be added in order");
        for (w, n) in counts {
            let next = self.terms.len() as u32;
            let tid = match self.terms.get(w.as_str()) {
                Some(t) => *t,
                None => {
                    self.terms.insert(w.clone(), next);
                    next
                }
            };
            let t = tid as usize;
            if t == self.postings.len() {
                self.postings.push(Vec::new());
                self.blocks.push(Vec::new());
                self.term_max_tf.push(0);
                self.term_min_dl.push(u32::MAX);
            }
            let p_idx = self.postings[t].len();
            self.postings[t].push((row, *n, tokens.min(u16::MAX as u32) as u16));
            if p_idx % BM_BLOCK == 0 {
                self.blocks[t].push(BlockSummary { max_tf: *n, min_dl: tokens });
            } else if let Some(last) = self.blocks[t].last_mut() {
                last.max_tf = last.max_tf.max(*n);
                last.min_dl = last.min_dl.min(tokens);
            }
            self.term_max_tf[t] = self.term_max_tf[t].max(*n);
            self.term_min_dl[t] = self.term_min_dl.get(t).copied().unwrap_or(u32::MAX).min(tokens);
        }
        self.doc_len.push(tokens);
        self.total_len += tokens as u64;
    }

    pub fn len(&self) -> usize {
        self.doc_len.len()
    }

    /// Serialize to a compact binary form.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut terms: Vec<(&String, &u32)> = self.terms.iter().collect();
        terms.sort_by_key(|t| *t.1);
        let mut out = Vec::new();
        out.extend_from_slice(&(terms.len() as u32).to_le_bytes());
        for (t, id) in terms {
            let plist = &self.postings[*id as usize];
            out.extend_from_slice(&(t.len() as u16).to_le_bytes());
            out.extend_from_slice(t.as_bytes());
            out.extend_from_slice(&(plist.len() as u32).to_le_bytes());
            for (row, tf, _) in plist {
                out.extend_from_slice(&row.to_le_bytes());
                out.extend_from_slice(&tf.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.doc_len.len() as u32).to_le_bytes());
        for d in &self.doc_len {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut i = 0;
        let mut take = |n: usize| {
            let s = b.get(i..i + n)?;
            i += n;
            Some(s)
        };
        let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
        let nterms = u32_(take(4)?) as usize;
        let mut raw_terms = Vec::with_capacity(nterms);
        for _ in 0..nterms {
            let tl = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
            let t = std::str::from_utf8(take(tl)?).ok()?.to_string();
            let n = u32_(take(4)?) as usize;
            let raw = take(n * 6)?;
            let plist: Vec<(u32, u16, u16)> =
                raw.chunks_exact(6).map(|c| (u32_(&c[..4]), u16::from_le_bytes([c[4], c[5]]), 0)).collect();
            raw_terms.push((t, plist));
        }
        let nd = u32_(take(4)?) as usize;
        let doc_len: Vec<u32> = take(nd * 4)?.chunks_exact(4).map(u32_).collect();
        let mut me = Bm25 { doc_len, ..Default::default() };
        me.total_len = me.doc_len.iter().map(|d| *d as u64).sum();
        for (id, (t, mut plist)) in raw_terms.into_iter().enumerate() {
            let mut bsum = Vec::with_capacity(plist.len().div_ceil(BM_BLOCK));
            let mut max_tf = 0u16;
            let mut min_dl = u32::MAX;
            for chunk in plist.chunks_mut(BM_BLOCK) {
                let mut bmax = 0u16;
                let mut bmin = u32::MAX;
                for &mut (row, tf, ref mut short) in chunk {
                    let dl = *me.doc_len.get(row as usize)?;
                    *short = dl.min(u16::MAX as u32) as u16;
                    bmax = bmax.max(tf);
                    bmin = bmin.min(dl);
                }
                max_tf = max_tf.max(bmax);
                min_dl = min_dl.min(bmin);
                bsum.push(BlockSummary { max_tf: bmax, min_dl: bmin });
            }
            me.terms.insert(t, id as u32);
            me.postings.push(plist);
            me.blocks.push(bsum);
            me.term_max_tf.push(max_tf);
            me.term_min_dl.push(min_dl);
        }
        Some(me)
    }

    #[inline]
    fn passage_length(&self, row: usize, short: u16) -> f32 {
        if short == u16::MAX { self.doc_len[row] as f32 } else { short as f32 }
    }

    /// Resolve a term's internal posting ID once to avoid repeated HashMap lookups.
    #[inline]
    pub fn term_id(&self, term: &str) -> Option<usize> {
        self.terms.get(term).map(|&t| t as usize)
    }

    /// Whether `row` contains pre-resolved posting ID `tid`.
    #[inline]
    pub fn contains_tid(&self, tid: usize, row: u32) -> bool {
        self.postings[tid].binary_search_by_key(&row, |p| p.0).is_ok()
    }

    /// Whether `row` contains exact `term` (postings are sorted by row, so this is a binary search).
    pub fn contains(&self, term: &str, row: u32) -> bool {
        self.terms.get(term).is_some_and(|&t| self.postings[t as usize].binary_search_by_key(&row, |p| p.0).is_ok())
    }

    /// Whether `row` contains exact `term` or its morphological `~stem`.
    pub fn contains_or_stem(&self, term: &str, row: u32) -> bool {
        if self.contains(term, row) {
            return true;
        }
        let st = text::stem(term);
        st != term && self.contains(&format!("~{st}"), row)
    }

    /// Exact rows only. Callers must bound the document frequency before iterating.
    pub(crate) fn exact_rows(&self, term: &str) -> impl Iterator<Item = u32> + '_ {
        self.terms.get(term).into_iter()
            .flat_map(|&t| self.postings[t as usize].iter().map(|p| p.0))
    }

    /// How many passages contain `term`.
    pub fn df(&self, term: &str) -> usize {
        self.terms.get(term).map_or(0, |&t| self.postings[t as usize].len())
    }

    /// Ultra-conservative typo resolution for an unseen query word:
    /// - requires ASCII alphabetic `len >= 6`, unseen in both exact & `~stem` postings,
    /// - requires matching first character (`w[0] == cand[0]`) and exact Damerau-Levenshtein
    ///   distance == 1 against live (unmasked) surface terms in the vault,
    /// - rejects ambiguous matches whenever two candidate terms have distinct stems.
    pub fn unique_typo_match(&self, word: &str, mask: &Bits) -> Option<String> {
        if word.len() < 6 || !word.is_ascii() || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        if self.terms.contains_key(word) {
            return None;
        }
        let st = text::stem(word);
        if st != word && self.terms.contains_key(&format!("~{st}")) {
            return None;
        }
        // For a large dictionary, generate the edit neighborhood instead of
        // visiting every key. Both paths use the same live/ambiguity checks.
        if self.terms.len() >= 8192 && word.len() <= 48 && word.bytes().all(|b| b.is_ascii_lowercase()) {
            let mut candidates = Vec::new();
            let mut probe = |bytes: &[u8]| {
                if let Some(pair) = self.terms.get_key_value(std::str::from_utf8(bytes).unwrap()) {
                    candidates.push(pair);
                }
            };
            let mut buf = word.as_bytes().to_vec();
            for i in 1..buf.len() {
                let old = buf.remove(i);
                probe(&buf);
                buf.insert(i, old);
                for b in (b'a'..=b'z').chain(b'A'..=b'Z') {
                    buf[i] = b;
                    probe(&buf);
                }
                buf[i] = old;
                if i+1 < buf.len() {
                    buf.swap(i,i+1);
                    probe(&buf);
                    buf.swap(i,i+1);
                }
            }
            for i in 1..=buf.len() {
                buf.insert(i, b'a');
                for b in (b'a'..=b'z').chain(b'A'..=b'Z') {
                    buf[i] = b;
                    probe(&buf);
                }
                buf.remove(i);
            }
            return self.choose_typo(word, mask, candidates);
        }
        self.choose_typo(word, mask, &self.terms)
    }

    fn choose_typo<'a>(&self, word: &str, mask: &Bits,
        terms: impl IntoIterator<Item=(&'a String, &'a u32)>) -> Option<String> {
        let w0 = word.as_bytes()[0];
        let mut best: Option<(String, String, usize)> = None; // (surface, stem, live_df)
        for (term, &tid) in terms {
            if term.starts_with('~')
                || term.len() < 6
                || term.len().abs_diff(word.len()) > 1
                || term.as_bytes()[0] != w0
                || !term.bytes().all(|b| b.is_ascii_alphabetic())
            {
                continue;
            }
            if !text::is_damerau_dist_1(word, term) {
                continue;
            }
            let live_df = self.postings[tid as usize].iter().filter(|&&(r, _, _)| !mask.get(r as usize)).count();
            if live_df == 0 {
                continue;
            }
            let cand_stem = text::stem(term);
            match &mut best {
                None => best = Some((term.clone(), cand_stem, live_df)),
                Some((prev_surf, prev_stem, prev_df)) => {
                    if *prev_stem != cand_stem {
                        return None; // ambiguous across distinct word roots: refuse!
                    }
                    if live_df > *prev_df {
                        *prev_surf = term.clone();
                        *prev_df = live_df;
                    }
                }
            }
        }
        best.map(|(surf, _, _)| surf)
    }

    /// Inverse document frequency of a term; falls back to `~stem` IDF when exact `term` is unseen.
    pub fn idf(&self, term: &str) -> f32 {
        let n = self.doc_len.len() as f32;
        if let Some(&tid) = self.terms.get(term) {
            let df = self.postings[tid as usize].len() as f32;
            return (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
        }
        let st = text::stem(term);
        if st != term {
            if let Some(&tid) = self.terms.get(&format!("~{st}")) {
                let df = self.postings[tid as usize].len() as f32;
                return STEM_WEIGHT * (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            }
        }
        0.0
    }

    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    /// Top `k` rows for the query words (exact surface tokens only), skipping rows set in `mask`.
    pub fn search(&self, query: &[String], k: usize, mask: &Bits) -> Vec<(u32, f32)> {
        self.search_with_stem(query, k, mask, false)
    }

    /// Top `k` rows for the query words, optionally matching morphological `~stem` tokens
    /// (at `STEM_WEIGHT`) on passages that did not match the exact surface word.
    pub fn search_with_stem(&self, query: &[String], k: usize, mask: &Bits, use_stem: bool) -> Vec<(u32, f32)> {
        let weighted: Vec<(&str, f32)> = query.iter().map(|w| (w.as_str(), 1.0)).collect();
        self.search_weighted(&weighted, k, mask, use_stem)
    }

    // Work on contiguous ranges of passage IDs so the score array and
    // exact/stem markers stay in L1. Each posting is read at most once.
    pub(crate) fn document_search(&self, query: &[(&str, f32)], k: usize, mask: &Bits, use_stem: bool) -> Vec<(u32, f32)> {
        if query.len() > 32 || self.doc_len.len() < 4096 {
            return self.search_weighted(query, k, mask, use_stem);
        }
        let n = self.doc_len.len() as f32;
        let avg = (self.total_len as f32 / n).max(1e-6);
        let mut streams = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut stems = std::collections::HashSet::new();
        for (i, &(word, weight)) in query.iter().enumerate() {
            if !seen.insert(word) || weight <= 0.0 {
                continue;
            }
            let mut add = |key: &str, stem: bool| {
                if let Some(&tid) = self.terms.get(key) {
                    let rows = &self.postings[tid as usize][..];
                    let df = rows.len() as f32;
                    let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                    let multiplier = if stem { weight * STEM_WEIGHT } else { weight };
                    streams.push((rows, multiplier * idf, i as u8, stem));
                }
            };
            add(word, false);
            if use_stem {
                let root = text::stem(word);
                if root != word && stems.insert(root.clone()) {
                    add(&format!("~{root}"), true);
                }
            }
        }
        const TILE: usize = 2048;
        let mut scores = [0f32; TILE];
        let mut exact = [u8::MAX; TILE];
        let mut touched = Vec::with_capacity(TILE);
        let mut top = TopK::new(k);
        while let Some(first) = streams.iter().filter_map(|s| s.0.first().map(|p| p.0)).min() {
            let start = first as usize / TILE * TILE;
            for (list, idf, group, stem) in &mut streams {
                let mut consumed = 0;
                for &(row, tf, short) in list.iter() {
                    let r = row as usize;
                    if r >= start + TILE {
                        break;
                    }
                    consumed += 1;
                    let offset = r - start;
                    if mask.get(r) || (*stem && exact[offset] == *group) {
                        continue;
                    }
                    if !*stem {
                        exact[offset] = *group;
                    }
                    if scores[offset] == 0.0 {
                        touched.push(offset);
                    }
                    scores[offset] += *idf * bm25_tf_norm(tf as f32, self.passage_length(r, short), avg);
                }
                *list = &list[consumed..];
            }
            for offset in touched.drain(..) {
                top.push(scores[offset], (start + offset) as u32);
                scores[offset] = 0.0;
                exact[offset] = u8::MAX;
            }
        }
        top.into_sorted()
    }

    /// Like `search_with_stem`, with per-query-term importance multipliers (e.g. downweighting
    /// interrogative/grammatical scaffolding so content nouns/verbs dominate BM25).
    pub fn search_weighted(&self, query: &[(&str, f32)], k: usize, mask: &Bits, use_stem: bool) -> Vec<(u32, f32)> {
        let n = self.doc_len.len();
        if n == 0 || k == 0 {
            return Vec::new();
        }
        let avg = (self.total_len as f32 / n as f32).max(1e-6);

        struct QGroup {
            exact: Option<(usize, f32, f32)>,
            stem: Option<(usize, f32, f32)>,
            upper: f32,
        }

        let term_info = |key: &str, weight: f32| -> Option<(usize, f32, f32)> {
            if weight <= 0.0 {
                return None;
            }
            let &tid = self.terms.get(key)?;
            let t = tid as usize;
            let df = self.postings[t].len() as f32;
            let idf = weight * (1.0 + (n as f32 - df + 0.5) / (df + 0.5)).ln();
            if idf <= 0.0 {
                return None;
            }
            let up = idf * bm25_tf_norm(self.term_max_tf[t] as f32, self.term_min_dl[t] as f32, avg);
            Some((t, idf, up))
        };

        let mut seen = std::collections::HashSet::with_capacity(query.len());
        let mut seen_stems = std::collections::HashSet::with_capacity(query.len());
        let mut groups: Vec<QGroup> = Vec::with_capacity(query.len());
        for &(w, qwt) in query {
            if !seen.insert(w) {
                continue;
            }
            let exact = term_info(w, qwt);
            let stem = if use_stem {
                let st = text::stem(w);
                if st != w && seen_stems.insert(st.clone()) {
                    term_info(&format!("~{st}"), qwt * STEM_WEIGHT)
                } else {
                    None
                }
            } else {
                None
            };
            let upper = exact.map_or(0.0, |x| x.2).max(stem.map_or(0.0, |x| x.2));
            if upper > 0.0 {
                groups.push(QGroup { exact, stem, upper });
            }
        }
        if groups.is_empty() {
            return Vec::new();
        }
        groups.sort_by(|a, b| b.upper.total_cmp(&a.upper));

        // Adaptive exact BM25 dispatch (Turbo v5.1):
        // - Zipfian / selective queries (min_df < n / 12 and n >= 1024): exact Block-Max WAND.
        // - Small vaults or ultra-dense uniform postings: lock-free branchless Flat TAAT / L2 parallel TAAT.
        let min_df = groups
            .iter()
            .filter_map(|g| {
                let e = g.exact.map(|(t, _, _)| self.postings[t].len());
                let s = g.stem.map(|(t, _, _)| self.postings[t].len());
                match (e, s) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            })
            .min()
            .unwrap_or(0);

        if n < 8192 || min_df >= n / 12 {
            let c_dl = K1 * (1.0 - B);
            let b_avg = K1 * B / avg;
            let k1p1 = K1 + 1.0;

            let threads = rayon::current_num_threads();
            let any_masked = mask.any_set();
            if n >= 16_384 && threads > 1 {
                let n_chunks = if n >= 300_000 {
                    (threads * 2).clamp(8, 32)
                } else {
                    threads.clamp(4, 16)
                };
                let chunk_sz = n.div_ceil(n_chunks);
                let doc_len = &self.doc_len;
                let postings = &self.postings;

                #[derive(Default)]
                struct ParChunkScratch {
                    gen: u32,
                    wgen: u32,
                    acc: Vec<(u32, f32)>,
                    exact_hit: Vec<u32>,
                    touched: Vec<u32>,
                }
                thread_local! {
                    static TLS_PAR_BM25: std::cell::RefCell<ParChunkScratch> = std::cell::RefCell::new(ParChunkScratch::default());
                }

                let merged = (0..n_chunks)
                    .into_par_iter()
                    .map(|ci| {
                        let lo = (ci * chunk_sz) as u32;
                        let hi = ((ci + 1) * chunk_sz).min(n) as u32;
                        let len = (hi - lo) as usize;
                        if len == 0 {
                            return TopK::new(k);
                        }
                        TLS_PAR_BM25.with(|cell| {
                            let mut sc = cell.borrow_mut();
                            sc.gen = sc.gen.wrapping_add(1);
                            if sc.gen == 0 {
                                sc.acc.fill((0, 0.0));
                                sc.gen = 1;
                            }
                            let gen = sc.gen;
                            if sc.acc.len() < len {
                                sc.acc.resize(len, (0, 0.0));
                            }
                            if sc.exact_hit.len() < len {
                                sc.exact_hit.resize(len, 0);
                            }
                            sc.touched.clear();

                            for g in &groups {
                                sc.wgen = sc.wgen.wrapping_add(1);
                                if sc.wgen == 0 {
                                    sc.exact_hit.fill(0);
                                    sc.wgen = 1;
                                }
                                let wgen = sc.wgen;
                                let has_stem = g.stem.is_some();
                                if let Some((t, idf, _)) = g.exact {
                                    let plist = &postings[t];
                                    let start = plist.partition_point(|&(r, _, _)| r < lo);
                                    let end = plist[start..].partition_point(|&(r, _, _)| r < hi) + start;
                                    let scale = idf * k1p1;
                                    for &(row, tf, short) in &plist[start..end] {
                                        let r = row as usize;
                                        if any_masked && mask.get(r) {
                                            continue;
                                        }
                                        let off = (row - lo) as usize;
                                        if has_stem {
                                            sc.exact_hit[off] = wgen;
                                        }
                                        let tff = tf as f32;
                                        let add = scale * tff / (tff + c_dl + b_avg * (if short == u16::MAX { doc_len[r] as f32 } else { short as f32 }));
                                        let e = &mut sc.acc[off];
                                        if e.0 == gen {
                                            e.1 += add;
                                        } else {
                                            e.0 = gen;
                                            e.1 = add;
                                            sc.touched.push(off as u32);
                                        }
                                    }
                                }
                                if let Some((t, idf, _)) = g.stem {
                                    let plist = &postings[t];
                                    let start = plist.partition_point(|&(r, _, _)| r < lo);
                                    let end = plist[start..].partition_point(|&(r, _, _)| r < hi) + start;
                                    let scale = idf * k1p1;
                                    for &(row, tf, short) in &plist[start..end] {
                                        let r = row as usize;
                                        let off = (row - lo) as usize;
                                        if (any_masked && mask.get(r)) || sc.exact_hit[off] == wgen {
                                            continue;
                                        }
                                        let tff = tf as f32;
                                        let add = scale * tff / (tff + c_dl + b_avg * (if short == u16::MAX { doc_len[r] as f32 } else { short as f32 }));
                                        let e = &mut sc.acc[off];
                                        if e.0 == gen {
                                            e.1 += add;
                                        } else {
                                            e.0 = gen;
                                            e.1 = add;
                                            sc.touched.push(off as u32);
                                        }
                                    }
                                }
                            }
                            let mut top = TopK::new(k);
                            if sc.touched.len() * 2 > len {
                                for (off, &(g_stamp, score)) in sc.acc[..len].iter().enumerate() {
                                    if g_stamp == gen {
                                        top.push(score, lo + off as u32);
                                    }
                                }
                            } else {
                                for &off in &sc.touched {
                                    top.push(sc.acc[off as usize].1, lo + off);
                                }
                            }
                            top
                        })
                    })
                    .reduce(|| TopK::new(k), TopK::merge);
                return merged.into_sorted();
            }

            thread_local! {
                static TLS_BM25: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
            }
            return TLS_BM25.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.gen = sc.gen.wrapping_add(1);
                if sc.gen == 0 {
                    sc.acc.fill((0, 0.0));
                    sc.gen = 1;
                }
                let gen = sc.gen;
                if sc.acc.len() < n {
                    sc.acc.resize(n, (0, 0.0));
                }
                if sc.exact_hit.len() < n {
                    sc.exact_hit.resize(n, 0);
                }
                sc.touched.clear();

                for g in &groups {
                    sc.word_gen = sc.word_gen.wrapping_add(1);
                    if sc.word_gen == 0 {
                        sc.exact_hit.fill(0);
                        sc.word_gen = 1;
                    }
                    let wgen = sc.word_gen;
                    let has_stem = g.stem.is_some();

                    if let Some((t, idf, _)) = g.exact {
                        let scale = idf * k1p1;
                        for &(row, tf, short) in &self.postings[t] {
                            let r = row as usize;
                            if mask.get(r) {
                                continue;
                            }
                            if has_stem {
                                sc.exact_hit[r] = wgen;
                            }
                            let tff = tf as f32;
                            let add = scale * tff / (tff + c_dl + b_avg * (self.passage_length(r, short)));
                            let entry = &mut sc.acc[r];
                            if entry.0 == gen {
                                entry.1 += add;
                            } else {
                                entry.0 = gen;
                                entry.1 = add;
                                sc.touched.push(row);
                            }
                        }
                    }
                    if let Some((t, idf, _)) = g.stem {
                        let scale = idf * k1p1;
                        for &(row, tf, short) in &self.postings[t] {
                            let r = row as usize;
                            if mask.get(r) || sc.exact_hit[r] == wgen {
                                continue;
                            }
                            let tff = tf as f32;
                            let add = scale * tff / (tff + c_dl + b_avg * (self.passage_length(r, short)));
                            let entry = &mut sc.acc[r];
                            if entry.0 == gen {
                                entry.1 += add;
                            } else {
                                entry.0 = gen;
                                entry.1 = add;
                                sc.touched.push(row);
                            }
                        }
                    }
                }
                let mut top = TopK::new(k);
                if sc.touched.len() * 2 > n {
                    for (r, &(g_stamp, score)) in sc.acc[..n].iter().enumerate() {
                        if g_stamp == gen {
                            top.push(score, r as u32);
                        }
                    }
                } else {
                    for &row in &sc.touched {
                        top.push(sc.acc[row as usize].1, row);
                    }
                }
                top.into_sorted()
            });
        }

        #[inline]
        fn gallop_advance(plist: &[(u32, u16, u16)], mut pos: usize, target: u32) -> usize {
            let len = plist.len();
            if pos >= len || plist[pos].0 >= target {
                return pos;
            }
            let mut step = 1usize;
            while pos + step < len && plist[pos + step].0 < target {
                pos += step;
                step <<= 1;
            }
            let hi = (pos + step + 1).min(len);
            let sub = &plist[pos..hi];
            pos + sub.partition_point(|&(r, _, _)| r < target)
        }

        struct SubCursor<'a> {
            plist: &'a [(u32, u16, u16)],
            blocks: &'a [BlockSummary],
            idf: f32,
            pos: usize,
        }
        impl<'a> SubCursor<'a> {
            #[inline]
            fn doc(&self) -> u32 {
                self.plist.get(self.pos).map_or(u32::MAX, |&(r, _, _)| r)
            }
            #[inline]
            fn advance_to(&mut self, target: u32) {
                self.pos = gallop_advance(self.plist, self.pos, target);
            }
            #[inline]
            fn block_info(&self, target: u32, avg: f32) -> (f32, u32) {
                if self.pos >= self.plist.len() {
                    return (0.0, u32::MAX);
                }
                let p = gallop_advance(self.plist, self.pos, target);
                if p >= self.plist.len() {
                    return (0.0, u32::MAX);
                }
                let bi = p / BM_BLOCK;
                let end_idx = ((bi + 1) * BM_BLOCK).min(self.plist.len()) - 1;
                let end_doc = self.plist[end_idx].0;
                if self.plist[bi * BM_BLOCK].0 > target {
                    return (0.0, self.plist[p].0.saturating_sub(1));
                }
                let bs = self.blocks[bi];
                let ub = self.idf * bm25_tf_norm(bs.max_tf as f32, bs.min_dl as f32, avg);
                (ub, end_doc)
            }
        }

        struct GroupCursor<'a> {
            exact: Option<SubCursor<'a>>,
            stem: Option<SubCursor<'a>>,
            upper: f32,
            cur_doc: u32,
        }
        impl<'a> GroupCursor<'a> {
            #[inline]
            fn refresh(&mut self) {
                let ed = self.exact.as_ref().map_or(u32::MAX, SubCursor::doc);
                let sd = self.stem.as_ref().map_or(u32::MAX, SubCursor::doc);
                self.cur_doc = ed.min(sd);
            }
            #[inline]
            fn advance_to(&mut self, target: u32) {
                if let Some(e) = &mut self.exact {
                    e.advance_to(target);
                }
                if let Some(s) = &mut self.stem {
                    s.advance_to(target);
                }
                self.refresh();
            }
            #[inline]
            fn block_info(&self, target: u32, avg: f32) -> (f32, u32) {
                let (eu, eend) = self
                    .exact
                    .as_ref()
                    .map_or((0.0, u32::MAX), |e| e.block_info(target, avg));
                let (su, send) = self
                    .stem
                    .as_ref()
                    .map_or((0.0, u32::MAX), |s| s.block_info(target, avg));
                (eu.max(su), eend.min(send))
            }
            #[inline]
            fn score_and_advance(&mut self, doc: u32, dl: f32, avg: f32) -> f32 {
                let mut sc = 0.0f32;
                let mut hit_exact = false;
                if let Some(e) = &mut self.exact {
                    if e.doc() == doc {
                        let tf = e.plist[e.pos].1 as f32;
                        sc = e.idf * bm25_tf_norm(tf, dl, avg);
                        e.pos += 1;
                        hit_exact = true;
                    }
                }
                if let Some(s) = &mut self.stem {
                    if s.doc() == doc {
                        if !hit_exact {
                            let tf = s.plist[s.pos].1 as f32;
                            sc = s.idf * bm25_tf_norm(tf, dl, avg);
                        }
                        s.pos += 1;
                    }
                }
                self.refresh();
                sc
            }
        }

        let mut cursors: Vec<GroupCursor<'_>> = groups
            .into_iter()
            .map(|g| {
                let mut gc = GroupCursor {
                    exact: g.exact.map(|(t, idf, _)| SubCursor {
                        plist: &self.postings[t],
                        blocks: &self.blocks[t],
                        idf,
                        pos: 0,
                    }),
                    stem: g.stem.map(|(t, idf, _)| SubCursor {
                        plist: &self.postings[t],
                        blocks: &self.blocks[t],
                        idf,
                        pos: 0,
                    }),
                    upper: g.upper,
                    cur_doc: u32::MAX,
                };
                gc.refresh();
                gc
            })
            .filter(|c| c.cur_doc != u32::MAX)
            .collect();

        let mut top = TopK::new(k);
        let m = cursors.len();
        if m == 0 {
            return Vec::new();
        }

        loop {
            for i in 1..m {
                let mut j = i;
                while j > 0 && cursors[j].cur_doc < cursors[j - 1].cur_doc {
                    cursors.swap(j, j - 1);
                    j -= 1;
                }
            }
            let thresh = top.threshold();
            let eps_thresh = if thresh > 0.0 { (thresh - 1e-4).max(0.0) } else { 0.0 };
            let mut ub = 0.0f32;
            let mut pivot = m;
            for (i, c) in cursors.iter().enumerate() {
                if c.cur_doc == u32::MAX {
                    break;
                }
                ub += c.upper;
                if ub > eps_thresh {
                    pivot = i;
                    break;
                }
            }
            if pivot == m {
                break;
            }
            let pivot_doc = cursors[pivot].cur_doc;
            if pivot_doc == u32::MAX {
                break;
            }
            while pivot + 1 < m && cursors[pivot + 1].cur_doc == pivot_doc {
                pivot += 1;
            }

            if eps_thresh > 0.0 {
                let mut block_ub = 0.0f32;
                let mut min_end = u32::MAX;
                for c in &cursors[..=pivot] {
                    let (bu, bend) = c.block_info(pivot_doc, avg);
                    block_ub += bu;
                    min_end = min_end.min(bend);
                }
                if block_ub <= eps_thresh {
                    let next_after = if pivot + 1 < m { cursors[pivot + 1].cur_doc } else { u32::MAX };
                    let jump = min_end.saturating_add(1).min(next_after).max(pivot_doc.saturating_add(1));
                    cursors[0].advance_to(jump);
                    continue;
                }
            }

            if cursors[0].cur_doc == pivot_doc {
                if mask.get(pivot_doc as usize) {
                    let next = pivot_doc.saturating_add(1);
                    for c in &mut cursors[..=pivot] {
                        if c.cur_doc == pivot_doc {
                            c.advance_to(next);
                        }
                    }
                } else {
                    let dl = self.doc_len[pivot_doc as usize] as f32;
                    let mut score = 0.0f64;
                    for c in &mut cursors[..=pivot] {
                        if c.cur_doc == pivot_doc {
                            score += c.score_and_advance(pivot_doc, dl, avg) as f64;
                        }
                    }
                    top.push(score as f32, pivot_doc);
                }
            } else {
                cursors[0].advance_to(pivot_doc);
            }
        }

        top.into_sorted()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::words;
    use rand::{seq::SliceRandom, Rng, SeedableRng};

    #[test]
    fn bounded_typos_match_exhaustive_with_masks() {
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        for row in 0..8200 {
            b.add(row, &[format!("item{row}")]);
            mask.push(false);
        }
        for word in ["library", "liberty", "libraries", "kitten", "bitten", "kitted", "libRary"] {
            b.add(mask.len() as u32, &[word.to_string()]);
            mask.push(false);
        }
        for row in [8206,8205,8200] {
            mask.set(row);
            for w in ["libray", "librery", "libraary", "librayr", "libraies", "kitter", "kittenn"] {
                assert_eq!(b.unique_typo_match(w,&mask), b.choose_typo(w,&mask,&b.terms), "{w}");
            }
        }
        assert_eq!(b.unique_typo_match("kittenn",&mask).as_deref(), Some("kitten"));
    }

    #[test]
    fn inline_lengths_survive_reload_and_overflow() {
        assert_eq!(std::mem::size_of::<(u32, u16, u16)>(), 8);
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        for row in 0..4100 {
            let len = [1, 65534, 65535, 100000][row % 4];
            b.add_counts(row as u32, &[("term".into(), 1)], len);
            mask.push(row % 13 == 0);
        }
        let bytes = b.to_bytes();
        let restored = Bm25::from_bytes(&bytes).unwrap();
        assert_eq!(bytes, restored.to_bytes());
        let avg = b.total_len as f32 / b.doc_len.len() as f32;
        for index in [&b, &restored] {
            let hits = index.document_search(&[("term", 1.0)], 4100, &mask, false);
            assert_eq!(hits.len(), 4100 - (0..4100).filter(|&i| mask.get(i)).count());
            for (row, score) in hits {
                let dl = b.doc_len[row as usize];
                assert_eq!(score, index.idf("term") * bm25_tf_norm(1.0, dl as f32, avg));
            }
        }
    }

    #[test]
    fn tiled_document_scores_match_weighted_bm25() {
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        for row in 0..8201 {
            let mut tokens=words("common");
            if row%3==0 { tokens.extend(words("bright bright painting")); }
            if row%5==1 { tokens.extend(words("painted rusty")); }
            if row%31==0 { tokens.extend(words("orchard")); }
            b.add_with_stems(row,&tokens,true);
            mask.push(row%7==0);
        }
        for terms in [vec![("bright",0.5),("painted",1.0),("orchard",1.0),("painted",1.0)],
                      vec![("common",1.0),("absent",1.0),("painting",1.0)]] {
            for stem in [true,false] {
                let all=b.search_weighted(&terms,9000,&mask,stem);
                let mut expected=all.clone();
                expected.sort_by_key(|x|x.0);
                let mut actual=b.document_search(&terms,9000,&mask,stem);
                actual.sort_by_key(|x|x.0);
                assert_eq!(actual.len(),expected.len());
                for ((i,x),(j,y)) in actual.into_iter().zip(expected) {
                    assert_eq!(i,j);
                    assert!((x-y).abs()<1e-5);
                }
                let top=b.document_search(&terms,17,&mask,stem);
                assert_eq!(top.len(),17);
                assert!(top.iter().zip(all).all(|((i,x),(_,y))| !mask.get(*i as usize) && (*x-y).abs()<1e-5));
            }
        }
    }

    #[test]
    fn dense_coverage_matches_literal_counts_across_updates() {
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        let terms = words("red wool light coat long warm winter classic");
        let mut start = 0;
        for end in [4101, 4333] {
            for row in start..end {
                let tokens: Vec<_> = terms.iter().enumerate()
                    .filter(|(j, _)| row % (j + 2) == 0).map(|(_, t)| t.clone()).collect();
                b.add(row as u32, &tokens);
                mask.push(row % 17 == 0);
            }
            mask.set(72);
            for count in 2..=8 {
                let mut expected = Vec::new();
                for row in 0..end {
                    let hits = (2..count+2).filter(|d| row % d == 0).count();
                    if hits > 0 && !mask.get(row) { expected.push((row as u32, hits as f32)); }
                }
                expected.sort_by(|a, b| b.1.total_cmp(&a.1));
                for k in [1, 48, 5000] {
                    assert_eq!(b.coverage(&terms[..count], k, &mask).unwrap(), expected[..k.min(expected.len())]);
                }
            }
            assert!(b.coverage(&words("red missing"), 10, &mask).is_none());
            assert!(b.coverage(&words("red red"), 10, &mask).is_none());
            start = end;
        }
    }

    #[test]
    fn ranks_rare_terms_higher() {
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        for (i, t) in ["the cat sat", "the dog sat", "the cabin by the lake"].iter().enumerate() {
            b.add(i as u32, &words(t));
            mask.push(false);
        }
        let r = b.search(&words("cabin"), 3, &mask);
        assert_eq!(r[0].0, 2);
        mask.set(2);
        assert!(b.search(&words("cabin"), 3, &mask).is_empty());
    }

    #[test]
    fn dual_stemming_matches_inflections_and_prefers_exact_match() {
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        for (i, t) in [
            "Melanie loves painting landscapes.",
            "Melanie painted a horse yesterday.",
            "Unrelated note about bicycles.",
        ]
        .iter()
        .enumerate()
        {
            b.add_with_stems(i as u32, &words(t), true);
            mask.push(false);
        }
        let r = b.search_with_stem(&words("what has Melanie painted?"), 3, &mask, true);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].0, 1, "exact surface match ranks first");
        assert_eq!(r[1].0, 0, "inflected `painting` still matches `painted`");
    }

    #[test]
    fn block_max_matches_exhaustive_bm25_exactly() {
        let vocab = [
            "the", "and", "to", "of", "in", "is", "it", "for", "with", "on", "river", "mountain", "lantern", "beacon",
            "glacier", "compass", "harbor", "orchard", "meadow", "workshop", "telescope", "notebook", "archive", "cobalt",
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(123);
        let mut b = Bm25::default();
        let mut mask = Bits::default();
        let mut docs = Vec::new();
        for r in 0..2000u32 {
            let len = rng.gen_range(8..60);
            let mut w: Vec<String> = (0..len)
                .map(|_| {
                    let idx = if rng.gen_bool(0.65) { rng.gen_range(0..10) } else { rng.gen_range(10..vocab.len()) };
                    vocab[idx].to_string()
                })
                .collect();
            if r % 137 == 0 {
                w.push("zirconium".into());
            }
            b.add(r, &w);
            mask.push(r % 17 == 0);
            docs.push(w);
        }

        let avg = docs.iter().map(Vec::len).sum::<usize>() as f32 / docs.len() as f32;
        for _ in 0..60 {
            let qlen = rng.gen_range(1..6);
            let mut q: Vec<String> = vocab.choose_multiple(&mut rng, qlen).map(|s| s.to_string()).collect();
            if rng.gen_bool(0.25) {
                q.push("zirconium".into());
            }
            let fast = b.search(&q, 10, &mask);

            let mut uniq = q.clone();
            uniq.sort();
            uniq.dedup();
            let mut ref_top = TopK::new(10);
            for (r, d) in docs.iter().enumerate() {
                if mask.get(r) {
                    continue;
                }
                let mut s = 0.0f32;
                for term in &uniq {
                    let tf = d.iter().filter(|w| *w == term).count() as f32;
                    if tf > 0.0 {
                        s += b.idf(term) * bm25_tf_norm(tf, d.len() as f32, avg);
                    }
                }
                if s > 0.0 {
                    ref_top.push(s, r as u32);
                }
            }
            let exact = ref_top.into_sorted();
            assert_eq!(fast.len(), exact.len());
            for ((r1, s1), (r2, s2)) in fast.iter().zip(&exact) {
                assert_eq!(r1, r2);
                assert!((s1 - s2).abs() < 1e-5, "{s1} vs {s2}");
            }
        }
    }
}
