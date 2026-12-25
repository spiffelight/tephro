//! cargo run --example witness --no-default-features
use tephro::search::{Change, Error, Index, Record, Scope, Search, Visibility};

fn events() -> Vec<Change> {
    [
        ("gate", 42, "a scout opened the gate", "Ada"),
        ("rumor", 46, "a merchant heard about the gate", "Lin"),
        ("secret", 47, "the scout took gold at the gate", "Kai"),
    ]
    .into_iter()
    .map(|(id, tick, text, witness)| {
        let mut event = Record::new(id, tick, text);
        event.time = Some(tick as i64);
        event.visibility = Visibility::Witnesses([witness.to_owned()].into());
        Change::Upsert(event)
    })
    .collect()
}

fn witnessed(events: &[Change], npc: &str) -> Result<Vec<String>, Error> {
    let mut world = Index::new("village")?;
    world.apply(events)?;
    let scope = Scope {
        collection: "village",
        witness: Some(npc),
    };
    let mut query = Search::new("gate scout gold");
    query.time = Some(0..48);
    query.candidates = 16;
    Ok(world
        .search(&scope, &query)?
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect())
}

fn main() -> Result<(), Error> {
    for id in witnessed(&events(), "Ada")? {
        println!("{id}");
    }
    Ok(())
}

#[test]
fn only_witnessed_events_survive_replay() {
    let mut changes = events();
    assert_eq!(witnessed(&changes, "Ada").unwrap(), ["gate"]);
    assert_eq!(witnessed(&changes, "Lin").unwrap(), ["rumor"]);
    changes.reverse();
    changes.extend(events());
    assert_eq!(witnessed(&changes, "Ada").unwrap(), ["gate"]);
    assert!(witnessed(&changes, "Noah").unwrap().is_empty());
}
