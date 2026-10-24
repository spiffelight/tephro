use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};
use unicode_segmentation::UnicodeSegmentation;

/// Casefold, apply NFKC and drop diacritics, so "Mökki" and "mokki" compare equal.
pub fn normalize(s: &str) -> String {
    let folded: String = s
        .nfkd()
        .filter(|c| !is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .collect();
    folded.nfkc().collect()
}

/// Normalized word tokens, split on Unicode word boundaries.
pub fn words(s: &str) -> Vec<String> {
    normalize(s).unicode_words().map(str::to_owned).collect()
}

/// Split a note body into passages of roughly `target` bytes on paragraph and sentence
/// boundaries. Long notes are indexed passage by passage and scored by their best passage.
pub fn passages(body: &str, target: usize) -> Vec<String> {
    let body = body.replace("\r\n", "\n");
    let mut out = Vec::new();
    let mut cur = String::new();
    for para in body.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let pieces: Vec<&str> = if para.len() > target {
            para.unicode_sentences().collect()
        } else {
            vec![para]
        };
        for piece in pieces {
            let piece = piece.trim();
            if piece.is_empty() {
                continue;
            }
            if !cur.is_empty() && cur.len() + piece.len() + 1 > target {
                out.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push('\n');
            }
            cur.push_str(piece);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// First `max` characters of `s` on a char boundary, with an ellipsis when cut.
pub fn snippet(s: &str, max: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let mut out: String = flat.chars().take(max).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_folds_case_and_diacritics() {
        assert_eq!(normalize("Mökki ÉTÉ"), "mokki ete");
    }

    #[test]
    fn passages_respect_target() {
        let body = "One.\n\nTwo two.\n\n".to_string() + &"Long sentence here. ".repeat(80);
        let parts = passages(&body, 200);
        assert!(parts.len() > 2);
        assert!(parts.iter().all(|p| p.len() <= 260));
    }
}
