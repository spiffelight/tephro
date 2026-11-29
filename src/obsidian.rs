//! Obsidian vaults: detected by their `.obsidian/` folder, read without changing them.
//!
//! In an Obsidian vault Tephro indexes a cleaned copy of each note's text: `[[Target|shown]]`
//! becomes the shown words, `![[photo.png]]` becomes "(image: photo)", so links and embeds
//! help search instead of adding syntax noise. The link targets and embedded files are kept
//! so results can tell the host model which notes a memory links to and which attachment
//! files it embeds (a vision model can open those itself).

use std::collections::HashMap;
use std::path::Path;

/// True when `dir` is an Obsidian vault (Obsidian creates `.obsidian/` on first open).
pub fn is_vault(dir: &Path) -> bool {
    dir.join(".obsidian").is_dir()
}

#[derive(Debug, Default, PartialEq)]
pub struct Cleaned {
    /// The text to index.
    pub text: String,
    /// `[[wikilink]]` targets (note names, without `#heading` or `|alias`), in order.
    pub links: Vec<String>,
    /// Embedded files that are not notes (images, PDFs, audio...), as written.
    pub embeds: Vec<String>,
}

const IMAGE: [&str; 8] = ["png", "jpg", "jpeg", "gif", "svg", "webp", "bmp", "avif"];

fn ext(name: &str) -> Option<String> {
    let file = name.rsplit('/').next().unwrap_or(name);
    file.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).filter(|e| !e.is_empty() && e.len() <= 5)
}

fn stem(name: &str) -> String {
    let file = name.rsplit('/').next().unwrap_or(name);
    let s = file.rsplit_once('.').map_or(file, |(s, _)| s);
    s.replace(['-', '_'], " ")
}

/// Rewrite Obsidian syntax into plain words and collect links and embeds.
pub fn clean(body: &str) -> Cleaned {
    let mut out = Cleaned::default();
    let mut rest = body;
    while let Some(start) = rest.find("[[") {
        let embed = start > 0 && rest.as_bytes()[start - 1] == b'!';
        let Some(len) = rest[start + 2..].find("]]") else { break };
        let inner = &rest[start + 2..start + 2 + len];
        out.text.push_str(&rest[..if embed { start - 1 } else { start }]);
        let (target_part, shown) = inner.split_once('|').map_or((inner, None), |(t, s)| (t, Some(s)));
        let (target, heading) = target_part.split_once('#').map_or((target_part, None), |(t, h)| (t, Some(h)));
        let target = target.trim();
        let is_note = ext(target).is_none_or(|e| e == "md");
        if embed && !is_note {
            let kind = if ext(target).is_some_and(|e| IMAGE.contains(&e.as_str())) { "image" } else { "attachment" };
            out.text.push_str(&format!("({kind}: {})", stem(target)));
            out.embeds.push(target.to_string());
        } else {
            // A link, or an embedded note: its words, as Obsidian shows them.
            let words = match (shown, heading) {
                (Some(s), _) if !embed => s.trim().to_string(),
                (_, Some(h)) if !target.is_empty() => format!("{target} {h}"),
                (_, Some(h)) => h.to_string(),
                _ => target.to_string(),
            };
            if !target.is_empty() {
                out.links.push(target.trim_end_matches(".md").to_string());
            }
            out.text.push_str(&if embed { format!("(embedded note: {words})") } else { words });
        }
        rest = &rest[start + 2 + len + 2..];
    }
    out.text.push_str(rest);
    // Markdown images `![alt](path)`: keep the alt text, remember local files.
    let text = std::mem::take(&mut out.text);
    let mut rest = text.as_str();
    while let Some(start) = rest.find("![") {
        let Some(mid) = rest[start..].find("](") else { break };
        let Some(end) = rest[start + mid..].find(')') else { break };
        let alt = &rest[start + 2..start + mid];
        let target = &rest[start + mid + 2..start + mid + end];
        out.text.push_str(&rest[..start]);
        let label = if alt.trim().is_empty() { stem(target) } else { alt.trim().to_string() };
        out.text.push_str(&format!("(image: {label})"));
        if !target.contains("://") {
            out.embeds.push(target.to_string());
        }
        rest = &rest[start + mid + end + 1..];
    }
    out.text.push_str(rest);
    out
}

/// Every non-note file in the vault by lowercase file name (Obsidian resolves embeds by
/// name anywhere in the vault), as vault-relative paths with forward slashes.
pub fn attachment_index(vault: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut stack = vec![vault.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if !name.ends_with(".md") {
                if let Ok(rel) = p.strip_prefix(vault) {
                    map.entry(name.to_lowercase()).or_insert_with(|| rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    map
}

/// Resolve an embed as written (`photo.png`, `Attachments/photo.png#x`) to a vault path.
pub fn resolve(embed: &str, index: &HashMap<String, String>) -> String {
    let name = embed.rsplit('/').next().unwrap_or(embed).to_lowercase();
    index.get(&name).cloned().unwrap_or_else(|| embed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_and_embeds_become_words() {
        let c = clean("See [[Settings]] and [[Command palette|the palette]], also [[Sync#Pricing]].\n![[trip-photo.png#x|600]] ![[Other note]] ![chart](img/sales.svg) ![x](https://e.com/a.png)");
        assert_eq!(c.links, vec!["Settings", "Command palette", "Sync", "Other note"]);
        assert_eq!(c.embeds, vec!["trip-photo.png", "img/sales.svg"]);        assert!(c.text.contains("See Settings and the palette, also Sync Pricing."), "{}", c.text);
        assert!(c.text.contains("(image: trip photo)") && c.text.contains("(embedded note: Other note)"), "{}", c.text);
        assert!(c.text.contains("(image: chart)") && !c.text.contains("!["), "{}", c.text);
    }

    #[test]
    fn plain_text_is_untouched() {
        let c = clean("No links here. [single] brackets and a ] stray.");
        assert_eq!(c.text, "No links here. [single] brackets and a ] stray.");
        assert!(c.links.is_empty() && c.embeds.is_empty());
    }
}
