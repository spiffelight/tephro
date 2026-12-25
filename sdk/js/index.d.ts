export class TephroError extends Error {
  status: number;
  constructor(message: string, status?: number);
}

export type Role = "user" | "assistant";

export interface TurnInput {
  role: Role;
  content?: string;
  text?: string;
  at?: string | Date;
}

export type MessageLike = TurnInput | [Role, string] | [Role, string, string | Date];

export interface TephroClientOptions {
  url?: string;
  token?: string | null;
  tenant?: string | null;
  userName?: string;
  assistantName?: string;
  fetch?: typeof fetch;
}

export interface RecallItem {
  id: string;
  title: string;
  text: string;
  p: number;
  why: string[];
  in_context: boolean;
  kind: "data";
  note_type: "episode" | "fact" | "preference" | "entity" | "self";
  source: string;
  created?: string | null;
  valid_from?: string | null;
  valid_to?: string | null;
  entities: string[];
  links?: Array<{ id: string; title: string }>;
  attachments?: string[];
}

export interface RecallResult {
  status: "confident" | "ambiguous" | "none";
  turn_id: string;
  items: RecallItem[];
  none_p: number;
  margin: number;
  pool_size: number;
  research_left: number;
  inject_block?: string;
  timing_us: number;
}

export interface ContextOptions {
  mode?: "full" | "compact" | "shortlist";
  facts?: number;
  chunks?: number;
  neighbours?: number;
  k?: number;
  contextSince?: string | null;
  asOf?: string;
}

export interface ContextResult {
  block: string;
  turn_id: string;
  fact_turn_id?: string;
  status: "confident" | "ambiguous" | "none";
  none_p: number;
  items: RecallItem[];
  excerpts?: string[];
}

export interface RememberOptions {
  type?: "episode" | "fact" | "preference" | "entity" | "self";
  source?: "user_stated" | "inferred" | "companion" | "imported";
  aliases?: string[];
  slot?: { subject: string; attribute: string; value: string };
  when?: string;
  created?: string;
  valid_from?: string;
  op_id?: string;
  about_turn?: string;
  supersedes?: string;
}

export interface RememberResult {
  id: string;
  relation: "new" | "duplicate" | "supersedes" | "contradicts" | "needs_decision";
  related: string[];
  similar: Array<{ id: string; title: string; score: number }>;
}

export interface ImportReport {
  conversations: number;
  turns: number;
  transcript_chunks: number;
  notes: number;
  skipped_existing: number;
}

export interface ConsolidateOptions {
  dry_run?: boolean;
  full?: boolean;
  dup_threshold?: number;
  max_notes?: number;
}

export interface ConsolidateReport {
  op_id: string;
  dry_run: boolean;
  scanned: number;
  duplicates: number;
  superseded: number;
  contradictions: number;
  elapsed_ms: number;
}

export interface UndoConsolidateReport {
  op_id: string;
  restored_notes: number;
}

export interface IngestDirOptions {
  extensions?: string[];
  max_file_bytes?: number;
  respect_gitignore?: boolean;
}

export interface IngestDirReport {
  scanned: number;
  ingested: number;
  updated: number;
  skipped_unchanged: number;
  skipped_ignored: number;
}

export interface ExplainReport {
  query: string;
  status: "confident" | "ambiguous" | "none";
  none_p: number;
  margin: number;
  timing_us: number;
  pool_size: number;
  embedder: string;
  ember_cross: boolean;
  neural_cross: string | null;
  items: Array<{
    rank: number;
    id: string;
    title: string;
    snippet: string;
    p: number;
    raw_logit: number;
    matched_terms: string[];
    why: string[];
    features: Array<{ name: string; value: number; weight: number; contribution: number }>;
  }>;
  comparison?: {
    winner_id: string;
    compared_id: string;
    compared_rank: number | null;
    logit_gap: number;
    top_deltas: Array<{ name: string; winner_contrib: number; compared_contrib: number; delta: number }>;
  };
}

export interface IngestGitReport {
  scanned: number;
  ingested: number;
  skipped_existing: number;
}

export interface DoctorReport {
  ok: boolean;
  live_notes: number;
  current_notes: number;
  superseded_notes: number;
  contradicted_notes: number;
  tombstones: number;
  passages: number;
  vector_bytes: number;
  int8: boolean;
  embedder: string;
  embedder_dim: number;
  ember_cross: boolean;
  neural_cross: string | null;
  journal_batches: number;
  watermark_entries: number;
  orphaned_marks: number;
  dangling_refs: number;
  stale_tmp_files: string[];
  verified_model_files: number;
  warnings: string[];
  errors: string[];
}

export interface StatsResult {
  notes: number;
  passages: number;
  vector_bytes: number;
  int8: boolean;
  aliases: number;
  params_version: number;
}

export class TephroClient {
  url: string;
  token: string | null;
  tenant: string | null;
  userName: string;
  assistantName: string;

  constructor(opts?: TephroClientOptions);
  forTenant(tenantId: string, overrides?: Partial<TephroClientOptions>): TephroClient;
  call<T = any>(op: string, args?: Record<string, any>): Promise<T>;
  health(): Promise<Record<string, any>>;
  context(conv: string, messages: MessageLike[], opts?: ContextOptions): Promise<ContextResult>;
  log(conv: string, messages: MessageLike[]): Promise<string[]>;
  extract(
    messages: MessageLike[],
    llm: (prompt: string) => Promise<string> | string,
    opts?: { max?: number; asOf?: string; userName?: string; assistantName?: string }
  ): Promise<Array<{ title: string; result: RememberResult }>>;
  afterTurn(
    conv: string,
    userText: string,
    assistantText: string,
    opts?: {
      llm?: (prompt: string) => Promise<string> | string;
      at?: string;
      extractEvery?: number;
    }
  ): Promise<{ logged: string[]; stored: Array<{ title: string; result: RememberResult }> }>;
  recall(
    query: string,
    opts?: {
      k?: number;
      exclude?: string[];
      round?: number;
      conv?: string;
      when?: string;
      about?: string;
      type?: string;
      transcript?: boolean;
      as_of?: string;
    }
  ): Promise<RecallResult>;
  remember(title: string, body: string, opts?: RememberOptions): Promise<RememberResult>;
  get(ids: string | string[]): Promise<Array<{ id: string; text: string | null }>>;
  forget(id: string): Promise<{ purged_from: string[]; convs_to_rebuild: string[]; host_note?: string }>;
  feedback(
    turnId: string,
    opts?: { used?: string[]; rejected?: string[]; correct?: string; correct_none?: boolean }
  ): Promise<{ ok: boolean }>;
  flush(): Promise<string[]>;
  dropLog(conv: string): Promise<{ ok: boolean }>;
  importData(
    payload:
      | unknown[]
      | Record<string, any>
      | string
      | { data?: unknown; jsonl?: string; text?: string; label?: string; markdown?: boolean }
  ): Promise<ImportReport>;
  compact(): Promise<{ compacted: boolean; stats: StatsResult }>;
  consolidate(opts?: ConsolidateOptions): Promise<ConsolidateReport>;
  undoConsolidate(opId: string): Promise<UndoConsolidateReport>;
  ingestDir(path: string, opts?: IngestDirOptions): Promise<IngestDirReport>;
  ingestGit(path: string, opts?: { max_commits?: number }): Promise<IngestGitReport>;
  explain(query: string, opts?: { k?: number; compare?: string }): Promise<ExplainReport>;
  doctor(opts?: { model_dir?: string; repair?: boolean }): Promise<DoctorReport>;
  checkpoint(): Promise<{ index_written: number; compacted: string[]; ms: number }>;
  stats(): Promise<StatsResult>;
  tools(format?: "openai" | "mcp"): Promise<any[]>;
  instructions(): Promise<string>;
  handleToolCall(name: string, args: string | Record<string, any>, conv?: string): Promise<string>;
}
