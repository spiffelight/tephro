#!/usr/bin/env node
// `npx tephro mcp <vault>`, `npx tephro server <vault>`, or `npx tephro <cli args>`.
// Runs the prebuilt binary for this platform, downloading it on first use.

import { spawn } from "node:child_process";
import { binaryPath } from "./server.mjs";

const COMMANDS = { mcp: "tephro-mcp", server: "tephro-server" };
const [first, ...rest] = process.argv.slice(2);

if (!first) {
  console.error(`usage:
  npx tephro mcp <vault-dir>             MCP server over stdio (for Claude, Cursor, ...)
  npx tephro server <vault-dir> [opts]   HTTP server (see: npx tephro server --help)
  npx tephro <command> ...               CLI (see: npx tephro --help)`);
  process.exit(2);
}

const name = COMMANDS[first] ?? "tephro";
const args = COMMANDS[first] ? rest : [first, ...rest];

try {
  const child = spawn(await binaryPath(name), args, { stdio: "inherit" });
  for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => child.kill(sig));
  child.on("exit", (code, signal) => (signal ? process.kill(process.pid, signal) : process.exit(code ?? 1)));
} catch (err) {
  console.error(err.message);
  process.exit(1);
}
