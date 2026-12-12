//! One-shot search of a trusted local folder. Rebuild the snapshot on each invocation.
//! cargo run --example folder --no-default-features -- docs retrieval
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use tephro::search::{Change, Index, Projection, Record, Scope, Search};

const MAX: u64 = 1 << 20;

fn snapshot(root: &Path) -> Result<Index> {
    let root = root.canonicalize()?;
    ensure!(root.is_dir(), "expected a directory");
    let mut index = Index::new("folder")?;
    let walk = ignore::WalkBuilder::new(&root)
        .require_git(false)
        .parents(false)
        .follow_links(false)
        .build();
    for entry in walk {
        let entry = entry?;
        if let Some(error) = entry.error() {
            return Err(anyhow::anyhow!("{error}"));
        }
        if !entry.file_type().is_some_and(|kind| kind.is_file()) {
            continue;
        }
        let path = entry.path();
        if !matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("md" | "txt" | "rs" | "py" | "js")
        ) {
            continue;
        }
        let target = path.canonicalize()?;
        ensure!(target.starts_with(&root), "file outside root");
        let relative = target
            .strip_prefix(&root)?
            .to_str()
            .context("non-UTF-8 path")?;
        let mut bytes = Vec::new();
        File::open(&target)?.take(MAX + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX || bytes.contains(&0) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        let mut record = Record::new(relative, 1, text);
        record.locator = Some(relative.to_owned());
        index.apply(&[Change::Upsert(record)])?;
    }
    Ok(index)
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args.next().context("provide a folder and query")?;
    let text = args
        .next()
        .context("missing query")?
        .into_string()
        .map_err(|_| anyhow::anyhow!("query must be UTF-8"))?;
    let index = snapshot(Path::new(&root))?;
    let scope = Scope {
        collection: "folder",
        witness: None,
    };
    let mut query = Search::new(&text);
    query.projection = Projection::Ranges;
    let page = index.search(&scope, &query)?;
    if page.candidate_limit_reached {
        eprintln!("candidate limit reached");
    }
    for hit in page.hits {
        for range in hit.matches {
            println!("{} {}..{}", hit.id, range.start, range.end);
        }
    }
    Ok(())
}

#[test]
fn ranges_are_file_relative_and_ignore_rules_apply() -> Result<()> {
    use std::fs;
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir(root.join("sub"))?;
    fs::write(root.join(".gitignore"), "skip.md\n")?;
    fs::write(root.join("skip.md"), "räv")?;
    fs::write(root.join("binary.txt"), b"\0test")?;
    fs::write(root.join("test.md"), "test")?;
    fs::write(root.join("sub/test.md"), "🐾 RÄV")?;
    let scope = Scope {
        collection: "folder",
        witness: None,
    };
    let mut query = Search::new("räv test");
    query.projection = Projection::Ranges;
    let results = snapshot(root)?.search(&scope, &query)?;
    assert_eq!(results.hits.len(), 2);
    assert_eq!(results.hits[0].matches, vec![5..9]);
    fs::remove_file(root.join("sub/test.md"))?;
    assert_eq!(snapshot(root)?.search(&scope, &query)?.hits.len(), 1);
    Ok(())
}
