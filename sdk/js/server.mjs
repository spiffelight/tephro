// Node-only helpers: fetch the prebuilt Tephro binaries for this platform from the
// GitHub release that matches this package's version, and start `tephro-server`.
// Zero dependencies; extraction uses the system `tar` (built into Windows 10+, macOS, Linux).

import { spawn, execFileSync } from "node:child_process";
import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { TephroClient } from "./index.mjs";

const VERSION = JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf8")).version;
const RELEASES = "https://github.com/spiffelight/tephro/releases/download";
const ASSETS = {
  "linux-x64": "tephro-linux-x86_64.tar.gz",
  "linux-arm64": "tephro-linux-arm64.tar.gz",
  "darwin-arm64": "tephro-macos-arm64.tar.gz",
  "darwin-x64": "tephro-macos-x86_64.tar.gz",
  "win32-x64": "tephro-windows-x86_64.zip",
};
const EXE = process.platform === "win32" ? ".exe" : "";

/** Tephro's cache directory, the same one the binaries use for the embedding model. */
function cacheDir() {
  const e = process.env;
  if (e.TEPHRO_HOME) return e.TEPHRO_HOME;
  if (e.LOCALAPPDATA) return join(e.LOCALAPPDATA, "tephro");
  if (e.XDG_CACHE_HOME) return join(e.XDG_CACHE_HOME, "tephro");
  return join(homedir(), ".cache", "tephro");
}

let pending = null;

/**
 * Directory holding `tephro`, `tephro-server` and `tephro-mcp`. Downloads them once
 * (about 10 MB) unless `$TEPHRO_BIN_DIR` points at binaries you already have.
 */
export function ensureBinaries() {
  if (process.env.TEPHRO_BIN_DIR) return Promise.resolve(process.env.TEPHRO_BIN_DIR);
  return (pending ??= download());
}

async function download() {
  const dir = join(cacheDir(), "bin", `v${VERSION}`);
  if (existsSync(join(dir, `tephro-mcp${EXE}`))) return dir;
  const asset = ASSETS[`${process.platform}-${process.arch}`];
  if (!asset) {
    throw new Error(
      `tephro: no prebuilt binaries for ${process.platform}-${process.arch}; ` +
        "build them with `cargo install tephro` and set TEPHRO_BIN_DIR",
    );
  }
  const url = `${process.env.TEPHRO_RELEASE_URL || RELEASES}/v${VERSION}/${asset}`;
  const tmp = `${dir}.part-${process.pid}`;
  rmSync(tmp, { recursive: true, force: true });
  mkdirSync(tmp, { recursive: true });
  try {
    process.stderr.write(`tephro: downloading ${url} (first run only)\n`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`tephro: GET ${url} failed: HTTP ${res.status}`);
    const archive = join(tmp, asset);
    await pipeline(Readable.fromWeb(res.body), createWriteStream(archive));
    // On Windows, use the built-in bsdtar (reads .zip); Git's GNU tar may shadow it on PATH.
    const tar = process.platform === "win32" ? join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe") : "tar";
    execFileSync(tar, ["-xf", archive, "-C", tmp]);
    rmSync(archive);
    if (!existsSync(join(tmp, `tephro-mcp${EXE}`))) throw new Error(`tephro: ${asset} has no tephro-mcp${EXE}`);
    try {
      renameSync(tmp, dir);
    } catch (err) {
      if (!existsSync(join(dir, `tephro-mcp${EXE}`))) throw err; // else another process won the race
    }
    return dir;
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

/** Full path to one of the binaries: "tephro", "tephro-server" or "tephro-mcp". */
export async function binaryPath(name = "tephro") {
  return join(await ensureBinaries(), name + EXE);
}

/**
 * Start a local `tephro-server` and wait until it answers.
 * Returns `{ url, client, process, stop }`; `client` is a ready `TephroClient`.
 */
export async function startServer(opts = {}) {
  const {
    vault,
    tenantsDir,
    port = 7701,
    host = "127.0.0.1",
    model,
    emberCross,
    neuralCross,
    neuralCrossAlpha,
    neuralCrossTopN,
    cors,
    args = [],
    timeoutMs = 120000,
  } = opts;
  if (!vault && !tenantsDir) throw new Error("startServer needs `vault` or `tenantsDir`");
  const argv = [...(vault ? [vault] : ["--tenants-dir", tenantsDir]), "--port", String(port), "--host", host];
  if (model) argv.push("--model", model);
  if (emberCross) argv.push("--ember-cross", emberCross);
  if (neuralCross) argv.push("--neural-cross", neuralCross);
  if (neuralCrossAlpha !== undefined) argv.push("--neural-cross-alpha", String(neuralCrossAlpha));
  if (neuralCrossTopN !== undefined) argv.push("--neural-cross-top-n", String(neuralCrossTopN));
  if (cors) argv.push("--cors", cors);
  argv.push(...args);

  const env = opts.token ? { ...process.env, TEPHRO_TOKEN: opts.token } : process.env;
  const child = spawn(await binaryPath("tephro-server"), argv, { env, stdio: ["ignore", "ignore", "pipe"] });
  let stderr = "";
  child.stderr.on("data", (d) => {
    stderr = (stderr + d).slice(-4000);
    if (opts.verbose) process.stderr.write(d);
  });
  const exited = new Promise((resolve) => child.once("exit", resolve));

  const url = `http://${host}:${port}`;
  const client = new TephroClient({ ...opts.client, url, token: opts.token });
  const stop = async () => {
    if (child.exitCode === null) child.kill();
    await exited;
  };
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (child.exitCode !== null) throw new Error(`tephro-server exited (code ${child.exitCode}):\n${stderr}`);
    try {
      await client.health();
      return { url, client, process: child, stop };
    } catch {
      if (Date.now() > deadline) {
        await stop();
        throw new Error(`tephro-server did not answer on ${url} within ${timeoutMs} ms:\n${stderr}`);
      }
      await new Promise((r) => setTimeout(r, 150));
    }
  }
}
