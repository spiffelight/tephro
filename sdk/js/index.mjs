/**
 * Zero-dependency JavaScript / TypeScript client for `tephro-server`.
 * Works in Node 18+, Bun, Deno, Electron, Tauri, and browsers (start server with `--cors "*"`).
 */

export class TephroError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.name = "TephroError";
    this.status = status;
  }
}

function normalizeTurns(messages) {
  const out = [];
  for (const m of messages || []) {
    const role = Array.isArray(m) ? m[0] : m?.role;
    const rawText = Array.isArray(m) ? m[1] : (m?.content ?? m?.text);
    const at = Array.isArray(m) ? m[2] : m?.at;
    if ((role !== "user" && role !== "assistant") || typeof rawText !== "string" || !rawText.trim()) {
      continue;
    }
    const turn = { role, text: rawText };
    if (at) {
      turn.at = at instanceof Date ? at.toISOString() : String(at);
    }
    out.push(turn);
  }
  return out;
}

export class TephroClient {
  /**
   * @param {object} [opts]
   * @param {string} [opts.url="http://127.0.0.1:7701"] Base URL of `tephro-server`.
   * @param {string} [opts.token] Optional Bearer token (`TEPHRO_TOKEN`).
   * @param {string} [opts.tenant] Optional tenant ID when `tephro-server` runs with `--tenants-dir`.
   * @param {string} [opts.userName="User"] Speaker label for `extract()`.
   * @param {string} [opts.assistantName="Assistant"] Assistant label for `extract()`.
   * @param {typeof fetch} [opts.fetch] Custom fetch implementation if needed.
   */
  constructor(opts = {}) {
    this.url = String(opts.url || "http://127.0.0.1:7701").replace(/\/+$/, "");
    this.token = opts.token || null;
    this.tenant = opts.tenant || null;
    this.userName = opts.userName || "User";
    this.assistantName = opts.assistantName || "Assistant";
    this._fetch = opts.fetch || globalThis.fetch.bind(globalThis);
    this._convStart = new Map();
    this._sinceExtract = new Map();
  }

  /** Return a lightweight client scoped to `tenantId` sharing the same server connection. */
  forTenant(tenantId, overrides = {}) {
    return new TephroClient({
      url: this.url,
      token: this.token,
      userName: this.userName,
      assistantName: this.assistantName,
      fetch: this._fetch,
      ...overrides,
      tenant: tenantId,
    });
  }

  _headers(includeJson = true) {
    const h = {};
    if (includeJson) h["Content-Type"] = "application/json";
    if (this.token) h["Authorization"] = `Bearer ${this.token}`;
    if (this.tenant) h["X-Tephro-Tenant"] = this.tenant;
    return h;
  }

  _endpoint(op) {
    if (this.tenant) {
      return `${this.url}/v1/tenants/${encodeURIComponent(this.tenant)}/${op}`;
    }
    return `${this.url}/v1/${op}`;
  }

  /** Run any `tephro::api` JSON operation directly. */
  async call(op, args = {}) {
    const clean = {};
    for (const [k, v] of Object.entries(args || {})) {
      if (v !== undefined && v !== null) clean[k] = v;
    }
    const res = await this._fetch(this._endpoint(op), {
      method: "POST",
      headers: this._headers(true),
      body: JSON.stringify(clean),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new TephroError(body?.error || `HTTP ${res.status}`, res.status);
    }
    return body;
  }

  async health() {
    const res = await this._fetch(`${this.url}/v1/health`, {
      method: "GET",
      headers: this._headers(false),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new TephroError(body?.error || `HTTP ${res.status}`, res.status);
    return body;
  }

  /**
   * Search memory for the current turn and build a system-prompt block (`res.block`).
   * Modes: `"full"` (default), `"compact"`, or `"shortlist"`.
   */
  async context(conv, messages, opts = {}) {
    if (!this._convStart.has(conv)) {
      this._convStart.set(conv, new Date().toISOString());
    }
    const contextSince =
      opts.contextSince === undefined ? this._convStart.get(conv) : opts.contextSince;
    return this.call("context", {
      conv,
      turns: normalizeTurns(messages),
      mode: opts.mode || "full",
      facts: opts.facts,
      chunks: opts.chunks,
      neighbours: opts.neighbours,
      k: opts.k,
      context_since: contextSince,
      as_of: opts.asOf,
    });
  }

  /** Append turns to the dated transcript log for `conv`. */
  async log(conv, messages) {
    const res = await this.call("log", { conv, turns: normalizeTurns(messages) });
    return res.written || [];
  }

  /**
   * Ask your `llm(prompt)` function which durable facts / living entity profiles to save,
   * and store its JSON reply idempotently.
   */
  async extract(messages, llm, opts = {}) {
    const { prompt } = await this.call("extract_prompt", {
      turns: normalizeTurns(messages),
      max: opts.max ?? 5,
      as_of: opts.asOf,
      user_name: opts.userName || this.userName,
      assistant_name: opts.assistantName || this.assistantName,
    });
    const answer = await llm(prompt);
    try {
      const res = await this.call("apply_extraction", { answer: String(answer), as_of: opts.asOf });
      return res.stored || [];
    } catch (err) {
      if (err instanceof TephroError) return [];
      throw err;
    }
  }

  /**
   * Convenience post-turn hook: logs `(userText, assistantText)` and optionally runs
   * `extract()` every `extractEvery` turns when `opts.llm` is supplied.
   */
  async afterTurn(conv, userText, assistantText, opts = {}) {
    const written = await this.log(conv, [
      { role: "user", content: userText, at: opts.at },
      { role: "assistant", content: assistantText, at: opts.at },
    ]);
    let stored = [];
    if (typeof opts.llm === "function") {
      const buf = this._sinceExtract.get(conv) || [];
      buf.push({ role: "user", content: userText }, { role: "assistant", content: assistantText });
      const every = opts.extractEvery ?? 1;
      if (buf.length >= 2 * every) {
        this._sinceExtract.delete(conv);
        stored = await this.extract(buf, opts.llm, { asOf: opts.at });
      } else {
        this._sinceExtract.set(conv, buf);
      }
    }
    return { logged: written, stored };
  }

  async recall(query, opts = {}) {
    return this.call("recall", { query, ...opts });
  }

  async remember(title, body, opts = {}) {
    return this.call("remember", { title, body, ...opts });
  }

  async get(ids) {
    return this.call("get", { ids: Array.isArray(ids) ? ids : [ids] });
  }

  async forget(id) {
    return this.call("forget", { id });
  }

  async feedback(turnId, opts = {}) {
    return this.call("feedback", { turn_id: turnId, ...opts });
  }

  async flush() {
    const res = await this.call("flush");
    return res.written || [];
  }

  async dropLog(conv) {
    return this.call("drop_log", { conv });
  }

  /**
   * Import ChatGPT/Claude `conversations.json` data, OpenAI/ShareGPT arrays, JSONL strings,
   * or plain text/Markdown documents idempotently.
   */
  async importData(payload) {
    if (typeof payload === "string") {
      return this.call("import", { jsonl: payload });
    }
    if (Array.isArray(payload)) {
      return this.call("import", { data: payload });
    }
    if (payload && typeof payload === "object" && ("data" in payload || "jsonl" in payload || "text" in payload)) {
      return this.call("import", payload);
    }
    return this.call("import", { data: payload });
  }

  async compact() {
    return this.call("compact");
  }

  /**
   * Run reversible zero-LLM memory consolidation (duplicate hygiene, temporal supersession,
   * and conflict surfacing). Operates strictly on marks; roll back with `undoConsolidate(opId)`.
   */
  async consolidate(opts = {}) {
    return this.call("consolidate", opts);
  }

  /** Atomically roll back a previous `consolidate()` pass by its `op_id`. */
  async undoConsolidate(opId) {
    return this.call("undo_consolidate", { op_id: opId });
  }

  /** Incrementally ingest a repository or folder (respecting `.gitignore`, extracting symbols). */
  async ingestDir(path, opts = {}) {
    return this.call("ingest_dir", { path, ...opts });
  }

  /** Explain how `query` ranked top memories with 14-feature contributions and optional `compare` id. */
  async explain(query, opts = {}) {
    return this.call("explain", { query, ...opts });
  }

  /** Incrementally ingest recent Git commit history (messages + file stats) from a local repo. */
  async ingestGit(path, opts = {}) {
    return this.call("ingest_git", { path, ...opts });
  }

  /** Run vault, marks/journal, mmap slab, and model SHA-256 diagnostics (pass `{ repair: true }` to clean). */
  async doctor(opts = {}) {
    return this.call("doctor", opts);
  }

  async checkpoint() {
    return this.call("checkpoint");
  }

  async stats() {
    return this.call("stats");
  }

  async tools(format = "openai") {
    return this.call(format === "openai" ? "openai_tools" : "tools");
  }

  async instructions() {
    return this.call("instructions");
  }

  /** Execute a model tool call and return a JSON string suitable for the tool message. */
  async handleToolCall(name, args, conv) {
    try {
      const parsed = typeof args === "string" ? JSON.parse(args) : { ...(args || {}) };
      if (conv && name === "recall" && !parsed.conv) parsed.conv = conv;
      const out = await this.call(name, parsed);
      return JSON.stringify(out);
    } catch (err) {
      return JSON.stringify({ error: err?.message || String(err) });
    }
  }
}
