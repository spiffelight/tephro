use std::collections::HashMap;

use crate::index::{Bits, TopK};

const K1: f32 = 1.2;
const B: f32 = 0.75;

/// (term, count) pairs for a passage's words, in first-seen order.
pub fn term_counts(words: &[String]) -> Vec<(String, u16)> {
    let mut idx: HashMap<&str, usize> = HashMap::new();
    let mut out: Vec<(String, u16)> = Vec::new();
    for w in words {
        match idx.get(w.as_str()) {
            Some(&i) => out[i].1 = out[i].1.saturating_add(1),
            None => {
                idx.insert(w.as_str(), out.len());
                out.push((w.clone(), 1));
            }
        }
    }
    out
}

/// In-memory BM25 over passages, with a dense score accumulator per query.
#[derive(Default)]
pub struct Bm25 {
    terms: HashMap<String, u32>,
    postings: Vec<Vec<(u32, u16)>>,
    doc_len: Vec<u32>,
    total_len: u64,
}

impl Bm25 {
    /// Add the next row. Rows must be added in order.
    pub fn add(&mut self, row: u32, words: &[String]) {
        let counts = term_counts(words);
        self.add_counts(row, &counts, words.len() as u32);
    }

    /// Add the next row from precomputed (term, count) pairs and its token count.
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
            if tid as usize == self.postings.len() {
                self.postings.push(Vec::new());
            }
            self.postings[tid as usize].push((row, *n));
        }
        self.doc_len.push(tokens);
        self.total_len += tokens as u64;
    }

    pub fn len(&self) -> usize {
        self.doc_len.len()
    }

    /// Serialize to a compact binary form (for the index snapshot prototype).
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
            for (row, tf) in plist {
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
        let mut me = Bm25::default();
        for id in 0..nterms {
            let tl = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
            let t = std::str::from_utf8(take(tl)?).ok()?.to_string();
            let n = u32_(take(4)?) as usize;
            let raw = take(n * 6)?;
            let plist = raw.chunks_exact(6).map(|c| (u32_(&c[..4]), u16::from_le_bytes([c[4], c[5]]))).collect();
            me.terms.insert(t, id as u32);
            me.postings.push(plist);
        }
        let nd = u32_(take(4)?) as usize;
        me.doc_len = take(nd * 4)?.chunks_exact(4).map(u32_).collect();
        me.total_len = me.doc_len.iter().map(|d| *d as u64).sum();
        Some(me)
    }

    /// Whether `row` contains `term` (postings are sorted by row, so this is a binary search).
    pub fn contains(&self, term: &str, row: u32) -> bool {
        self.terms.get(term).is_some_and(|&t| self.postings[t as usize].binary_search_by_key(&row, |p| p.0).is_ok())
    }

    /// How many passages contain `term`.
    pub fn df(&self, term: &str) -> usize {
        self.terms.get(term).map_or(0, |&t| self.postings[t as usize].len())
    }

    /// Inverse document frequency of a term; 0 for unknown terms.
    pub fn idf(&self, term: &str) -> f32 {
        let Some(&tid) = self.terms.get(term) else { return 0.0 };
        let n = self.doc_len.len() as f32;
        let df = self.postings[tid as usize].len() as f32;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    /// Top `k` rows for the query words, skipping rows set in `mask`.
    pub fn search(&self, query: &[String], k: usize, mask: &Bits) -> Vec<(u32, f32)> {
        let n = self.doc_len.len();
        if n == 0 {
            return Vec::new();
        }
        let avg = self.total_len as f32 / n as f32;
        let mut acc = vec![0.0f32; n];
        let mut touched: Vec<u32> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for w in query {
            if !seen.insert(w.as_str()) {
                continue;
            }
            let Some(&tid) = self.terms.get(w) else { continue };
            let plist = &self.postings[tid as usize];
            let df = plist.len() as f32;
            let idf = (1.0 + (n as f32 - df + 0.5) / (df + 0.5)).ln();
            for &(row, tf) in plist {
                let r = row as usize;
                if mask.get(r) {
                    continue;
                }
                let tf = tf as f32;
                let norm = tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * self.doc_len[r] as f32 / avg));
                if acc[r] == 0.0 {
                    touched.push(row);
                }
                acc[r] += idf * norm;
            }
        }
        let mut top = TopK::new(k);
        for row in touched {
            top.push(acc[row as usize], row);
        }
        top.into_sorted()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::words;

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
}
