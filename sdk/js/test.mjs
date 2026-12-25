import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { TephroClient, TephroError } from "./index.mjs";

test("TephroClient handles single-vault, tenant routing, afterTurn, and errors", async () => {
  const calls = [];
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      const parsed = body ? JSON.parse(body) : null;
      calls.push({ url: req.url, method: req.method, headers: req.headers, body: parsed });
      res.setHeader("Content-Type", "application/json");
      if (req.url === "/v1/health") {
        res.end(JSON.stringify({ ok: true }));
      } else if (req.url.endsWith("/context")) {
        res.end(JSON.stringify({ block: "# Memory\n- Pixel", turn_id: "t1", status: "confident", none_p: 0.05, items: [] }));
      } else if (req.url.endsWith("/log")) {
        res.end(JSON.stringify({ written: ["c1"] }));
      } else if (req.url.endsWith("/extract_prompt")) {
        res.end(JSON.stringify({ prompt: "Extract JSON" }));
      } else if (req.url.endsWith("/apply_extraction")) {
        res.end(JSON.stringify({ stored: [{ title: "Sam", result: { id: "e1", relation: "new", related: [], similar: [] } }] }));
      } else if (req.url.endsWith("/import")) {
        res.end(JSON.stringify({ conversations: 1, turns: 2, transcript_chunks: 1, notes: 0, skipped_existing: 0 }));
      } else if (req.url.endsWith("/consolidate")) {
        res.end(JSON.stringify({ op_id: "cons-1", dry_run: !!parsed?.dry_run, scanned: 5, duplicates: 1, superseded: 1, contradictions: 0, elapsed_ms: 1.2 }));
      } else if (req.url.endsWith("/undo_consolidate")) {
        res.end(JSON.stringify({ op_id: parsed?.op_id, restored_notes: 2 }));
      } else if (req.url.endsWith("/ingest_dir")) {
        res.end(JSON.stringify({ scanned: 3, ingested: 2, updated: 0, skipped_unchanged: 1, skipped_ignored: 0 }));
      } else if (req.url.endsWith("/ingest_git")) {
        res.end(JSON.stringify({ scanned: 5, ingested: 5, skipped_existing: 0 }));
      } else if (req.url.endsWith("/explain")) {
        res.end(JSON.stringify({ query: parsed?.query, status: "confident", none_p: 0.05, margin: 0.8, items: [] }));
      } else if (req.url.endsWith("/doctor")) {
        res.end(JSON.stringify({ ok: true, live_notes: 2, warnings: [], errors: [] }));
      } else {
        res.statusCode = 400;
        res.end(JSON.stringify({ error: "bad op" }));
      }
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    const base = new TephroClient({ url: `http://127.0.0.1:${port}`, token: "tok-1", userName: "Sam" });
    assert.deepEqual(await base.health(), { ok: true });

    const alice = base.forTenant("alice");
    const ctx = await alice.context("conv1", [["user", "Where is Pixel?"]]);
    assert.match(ctx.block, /Pixel/);
    assert.equal(calls.at(-1).url, "/v1/tenants/alice/context");
    assert.equal(calls.at(-1).headers["x-tephro-tenant"], "alice");
    assert.equal(calls.at(-1).headers["authorization"], "Bearer tok-1");

    const after = await alice.afterTurn("conv1", "I love pottery", "Nice!", {
      llm: async () => JSON.stringify({ memories: [{ title: "Sam", body: "Sam loves pottery.", type: "entity" }] }),
    });
    assert.deepEqual(after.logged, ["c1"]);
    assert.equal(after.stored.length, 1);

    const imp = await alice.importData([{ role: "user", content: "hi" }, { role: "assistant", content: "hello" }]);
    assert.equal(imp.conversations, 1);

    const cons = await alice.consolidate({ dry_run: true });
    assert.equal(cons.op_id, "cons-1");
    assert.equal(cons.dry_run, true);
    const undone = await alice.undoConsolidate("cons-1");
    assert.equal(undone.restored_notes, 2);

    const ing = await alice.ingestDir("/repo", { extensions: ["rs", "md"] });
    assert.equal(ing.ingested, 2);
    const gitRep = await alice.ingestGit("/repo", { max_commits: 10 });
    assert.equal(gitRep.ingested, 5);
    const exp = await alice.explain("test query", { k: 5 });
    assert.equal(exp.status, "confident");
    const doc = await alice.doctor();
    assert.equal(doc.ok, true);

    await assert.rejects(() => alice.call("nope"), TephroError);
  } finally {
    server.close();
  }
});
