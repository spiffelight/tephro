"""Tests for v0.4.0 features: code/Markdown hardening, reversible consolidate(), and NeuralCross wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

import tephro


def test_code_identifier_cross_style_and_markdown_breadcrumbs(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)

    (vault / "auth.md").write_text(
        "---\nid: auth_mod\ntags: [auth, code]\n---\n"
        "# Auth Session Helper\n\n"
        "```rust\n"
        "pub fn refresh_auth_token(ctx: &Context) -> Result<()> {\n"
        "    // Rotates expired bearer credentials with jittered retry.\n"
        "    Ok(())\n"
        "}\n"
        "```\n",
        encoding="utf-8",
    )
    filler = (
        "Standard operational procedures, dashboards, alerting thresholds, and routine maintenance "
        "windows occur every Tuesday morning with automated canary rollback checks across regions. "
    ) * 6
    (vault / "payments.md").write_text(
        "---\nid: pay_doc\ntags: [architecture]\n---\n"
        "# Payments Gateway Architecture\n\n"
        f"## Overview\n\n{filler}\n\n"
        "## Idempotency & Settlement\n\n"
        "### Retry Ceiling\n\n"
        "Settlement retries stop after 7 attempts over 48 hours and route to manual_ops_dlq.\n",
        encoding="utf-8",
    )

    with tephro.Memory(vault, model=str(tmp_path / "no-model"), watch=False) as mem:
        # camelCase query finds snake_case Rust function
        r1 = mem.recall("Where is refreshAuthToken implemented?", k=5)
        assert r1["items"][0]["id"] == "auth_mod"

        # Deep Markdown section carries heading breadcrumb AND answer into context block
        ctx = mem.context(
            "md_test",
            [{"role": "user", "content": "What is the retry ceiling for Payments Gateway settlement?"}],
            max_bytes=12_000,
        )
        assert "manual_ops_dlq" in ctx.block
        assert "Idempotency & Settlement" in ctx.block


def test_consolidate_dry_run_supersede_conflict_idempotent_and_undo(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)

    (vault / "rl_old.md").write_text(
        "---\nid: rl_old\nvalid_from: 2024-03-10\ncreated: 2024-03-10T12:00:00Z\n---\n"
        "# Rate Limiter Backend (Legacy)\n\n"
        "[2024-03-10] Rate limiter stores sliding-window counters in Redis Cluster.\n",
        encoding="utf-8",
    )
    (vault / "rl_new.md").write_text(
        "---\nid: rl_new\nvalid_from: 2025-11-18\ncreated: 2025-11-18T12:00:00Z\n---\n"
        "# Rate Limiter Backend (Update)\n\n"
        "[2025-11-18] Migrated rate limiter off Redis to an in-process DashMap token bucket.\n",
        encoding="utf-8",
    )
    (vault / "c1.md").write_text(
        "---\nid: c1\nvalid_from: 2025-11-18\ncreated: 2025-11-18T12:00:00Z\n---\n"
        "# Telemetry Export\n\nTelemetry export is enabled on port 4317.\n",
        encoding="utf-8",
    )
    (vault / "c2.md").write_text(
        "---\nid: c2\nvalid_from: 2025-11-18\ncreated: 2025-11-18T12:00:00Z\n---\n"
        "# Telemetry Export\n\nTelemetry export is not enabled on port 4317.\n",
        encoding="utf-8",
    )

    model_arg = str(tmp_path / "no-model")
    with tephro.Memory(vault, model=model_arg, watch=False) as mem:
        dry = mem.consolidate(dry_run=True)
        assert dry["dry_run"] is True
        assert dry["superseded"] == 1
        assert dry["contradictions"] == 1

        rep = mem.consolidate()
        assert rep["dry_run"] is False
        assert rep["superseded"] == 1
        assert rep["contradictions"] == 1
        op_id = rep["op_id"]
        assert op_id.startswith("cons-")

        # Second run is idempotent via incremental watermark.
        rep2 = mem.consolidate()
        assert rep2["scanned"] == 0
        assert rep2["actions"] == []

    # Persistence across reopen + atomic undo rollback.
    with tephro.Memory(vault, model=model_arg, watch=False) as mem:
        rep_reopen = mem.consolidate()
        assert rep_reopen["scanned"] == 0

        undo = mem.undo_consolidate(op_id)
        assert undo["op_id"] == op_id
        assert undo["restored_notes"] >= 3

        # After undo, dry-run detects the same actions again.
        dry_after = mem.consolidate(dry_run=True)
        assert dry_after["superseded"] == 1
        assert dry_after["contradictions"] == 1


def test_consolidate_state_write_failure_recovers_cleanly_on_reopen(tmp_path: Path) -> None:
    """Regression test: failing consolidate_state.json write must never orphan superseded marks."""
    vault = tmp_path / "vault_crash"
    vault.mkdir()
    (vault / "v1.md").write_text(
        "---\nid: v1\nvalid_from: 2024-03-10\ncreated: 2024-03-10T12:00:00Z\n---\n"
        "# Rate Limiter Backend (Legacy)\n\n"
        "[2024-03-10] Rate limiter stores sliding-window counters in Redis Cluster.\n",
        encoding="utf-8",
    )
    (vault / "v2.md").write_text(
        "---\nid: v2\nvalid_from: 2025-11-18\ncreated: 2025-11-18T12:00:00Z\n---\n"
        "# Rate Limiter Backend (Update)\n\n"
        "[2025-11-18] Migrated rate limiter off Redis to an in-process DashMap token bucket.\n",
        encoding="utf-8",
    )
    model_arg = str(tmp_path / "no-model")
    blocker = vault / ".tephro" / "consolidate_state.json.tmp"
    with tephro.Memory(vault, model=model_arg, watch=False) as mem:
        blocker.mkdir(parents=True, exist_ok=True)
        with pytest.raises((RuntimeError, tephro.TephroError)):
            mem.consolidate()
        blocker.rmdir()

    # Reopen vault: v1 must remain un-superseded and retry must produce a reversible batch.
    with tephro.Memory(vault, model=model_arg, watch=False) as mem:
        rep = mem.consolidate()
        assert rep["superseded"] == 1
        undo = mem.undo_consolidate(rep["op_id"])
        assert undo["restored_notes"] == 1


def test_ingest_dir_and_doctor_python_api(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "ignored").mkdir()
    (repo / "src" / "payments.py").write_text(
        "class LedgerWriter:\n    pass\n\ndef compute_settlement_fee(amount: float) -> float:\n    return amount * 0.01\n",
        encoding="utf-8",
    )
    (repo / "ignored" / "skip.py").write_text("def should_not_appear(): pass\n", encoding="utf-8")

    vault = tmp_path / "vault_ingest"
    model_arg = str(tmp_path / "no-model")
    with tephro.Memory(vault, model=model_arg, watch=False) as mem:
        r1 = mem.ingest_dir(repo)
        assert r1["ingested"] == 1
        assert r1["skipped_unchanged"] == 0
        hits = mem.recall("compute settlement fee LedgerWriter", k=5)["items"]
        assert hits and hits[0]["title"] == "src/payments.py"

        # Second call skips unchanged files cleanly.
        r2 = mem.ingest_dir(repo)
        assert r2["ingested"] == 0
        assert r2["skipped_unchanged"] == 1

        # Doctor passes cleanly on healthy vault and flags stale `.tmp`.
        doc = mem.doctor()
        assert doc["ok"] is True
        assert doc["live_notes"] >= 1
        assert doc["stale_tmp_files"] == []

        tmp_marker = vault / ".tephro" / "leftover.tmp"
        tmp_marker.write_text("x", encoding="utf-8")
        doc2 = mem.doctor()
        assert doc2["ok"] is True
        assert "leftover.tmp" in doc2["stale_tmp_files"]

        repaired = mem.doctor(repair=True)
        assert "leftover.tmp" in repaired["repair"]["removed_tmp_artifacts"]
        assert repaired["report"]["stale_tmp_files"] == []

        # Explain returns feature contributions, matched terms, and head-to-head comparison.
        other = mem.remember("Cooking", "Simmer tomato basil sauce for twenty minutes.")["id"]
        exp = mem.explain("compute settlement fee LedgerWriter", k=5, compare=other)
        assert exp["items"] and exp["items"][0]["title"] == "src/payments.py"
        assert exp["items"][0]["features"]
        assert exp["comparison"]["compared_id"] == other
        assert exp["comparison"]["logit_gap"] > 0.0


def test_neural_cross_missing_weights_raises_clean_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises((RuntimeError, tephro.TephroError), match="neural-cross weights not found"):
        tephro.Memory(
            ":memory:",
            model=str(tmp_path / "no-model"),
            neural_cross=tmp_path / "does-not-exist.bin",
        )
    monkeypatch.setenv("TEPHRO_HOME", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("TEPHRO_OFFLINE", "1")
    with pytest.raises(tephro.TephroError, match="TEPHRO_OFFLINE"):
        tephro.ensure_neural_cross("l2")
