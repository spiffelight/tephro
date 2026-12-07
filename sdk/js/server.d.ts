import type { ChildProcess } from "node:child_process";
import type { TephroClient, TephroClientOptions } from "./index.js";

export interface StartServerOptions {
  /** Single vault directory. Give this or `tenantsDir`. */
  vault?: string;
  /** Multi-tenant root: each tenant gets `<tenantsDir>/<id>`. */
  tenantsDir?: string;
  /** Default 7701. */
  port?: number;
  /** Default "127.0.0.1". */
  host?: string;
  /** Embedding model directory. Default: downloaded once into the cache. */
  model?: string;
  /** `Access-Control-Allow-Origin` value, e.g. "*". */
  cors?: string;
  /** Require `Authorization: Bearer <token>`; the returned client sends it. */
  token?: string;
  /** Extra `tephro-server` arguments. */
  args?: string[];
  /** Options for the returned client (userName, assistantName, ...). */
  client?: Omit<TephroClientOptions, "url" | "token">;
  /** Print the server's log to stderr. */
  verbose?: boolean;
  /** How long to wait for the server, including first-run downloads. Default 120000. */
  timeoutMs?: number;
}

export interface RunningServer {
  url: string;
  client: TephroClient;
  process: ChildProcess;
  stop(): Promise<void>;
}

/** Start a local tephro-server and wait until it answers. */
export function startServer(opts: StartServerOptions): Promise<RunningServer>;
/** Full path to "tephro", "tephro-server" or "tephro-mcp", downloading them on first use. */
export function binaryPath(name?: "tephro" | "tephro-server" | "tephro-mcp"): Promise<string>;
/** Directory holding the binaries, downloading them on first use. */
export function ensureBinaries(): Promise<string>;
