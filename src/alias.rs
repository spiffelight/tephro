use aho_corasick::{AhoCorasick, MatchKind};

use crate::text;

/// Finds every known name or alias in a text in one pass. Matches must sit on word
/// boundaries, so "Ann" does not fire inside "Annual".
#[derive(Default)]
pub struct AliasIndex {
    patterns: Vec<String>,
    owners: Vec<u32>,
    ac: Option<AhoCorasick>,
}

impl AliasIndex {
    /// Register `alias` for `owner` (a note index). Call `build` afterwards.
    pub fn add(&mut self, alias: &str, owner: u32) {
        let a = text::normalize(alias.trim());
        if a.chars().count() < 2 {
            return;
        }
        self.patterns.push(a);
        self.owners.push(owner);
    }

    /// Drop every alias of `owner` (after `forget`). Call `build` afterwards.
    pub fn remove_owner(&mut self, owner: u32) {
        let keep: Vec<bool> = self.owners.iter().map(|o| *o != owner).collect();
        let mut i = 0;
        self.patterns.retain(|_| {
            i += 1;
            keep[i - 1]
        });
        self.owners.retain(|o| *o != owner);
    }

    pub fn build(&mut self) {
        self.ac = if self.patterns.is_empty() {
            None
        } else {
            AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(&self.patterns).ok()
        };
    }

    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Owners whose aliases occur in `text`, in order of first appearance, deduplicated.
    pub fn find(&self, text_in: &str) -> Vec<u32> {
        self.find_matches(text_in).into_iter().map(|(o, _)| o).collect()
    }

    /// Like `find`, with the alias that matched for each owner.
    pub fn find_matches(&self, text_in: &str) -> Vec<(u32, String)> {
        let Some(ac) = &self.ac else { return Vec::new() };
        let t = text::normalize(text_in);
        let mut out: Vec<(u32, String)> = Vec::new();
        for m in ac.find_iter(&t) {
            let before = t[..m.start()].chars().next_back();
            let after = t[m.end()..].chars().next();
            let boundary = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric());
            if boundary(before) && boundary(after) {
                let owner = self.owners[m.pattern().as_usize()];
                if !out.iter().any(|(o, _)| *o == owner) {
                    out.push((owner, self.patterns[m.pattern().as_usize()].clone()));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_on_word_boundaries_and_folds_case() {
        let mut a = AliasIndex::default();
        a.add("Anna", 1);
        a.add("Mökki", 2);
        a.build();
        assert_eq!(a.find("I saw ANNA at the mokki"), vec![1, 2]);
        assert!(a.find("annual report").is_empty());
        a.remove_owner(1);
        a.build();
        assert_eq!(a.find("Anna"), Vec::<u32>::new());
    }
}
