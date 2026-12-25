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


def test_neural_cross_missing_weights_raises_clean_error(tmp_path: Path) -> None:
    with pytest.raises((RuntimeError, tephro.TephroError), match="neural-cross weights not found"):
        tephro.Memory(
            ":memory:",
            model=str(tmp_path / "no-model"),
            neural_cross=tmp_path / "does-not-exist.bin",
        )
