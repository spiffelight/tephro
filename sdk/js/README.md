# tephro (npm)

Local long-term memory for AI apps and agents. Node 18+. No dependencies.

## Give an AI agent memory (no code)

Add this to your MCP client config (Claude Desktop, Cursor, Windsurf, ...):

```json
{
  "mcpServers": {
    "tephro": { "command": "npx", "args": ["-y", "tephro", "mcp", "/path/to/vault"] }
  }
}
```

The vault is a normal folder, empty or an existing Obsidian vault. The first run downloads the Tephro binary (about 10 MB) and the embedding model (about 30 MB) once.

## Use it from code

```bash
npm install tephro
```

```js
import { startServer } from "tephro/server";

const { client: mem, stop } = await startServer({ vault: "./my-vault" });

// Before the reply: memories for the system prompt.
const ctx = await mem.context("conv-1", [{ role: "user", content: "What did I say about Tokyo?" }]);
// After the reply: log the turn.
await mem.afterTurn("conv-1", "What did I say about Tokyo?", reply);

await stop();
```

Already running `tephro-server` elsewhere? Use the client alone; it also works in Bun, Deno and browsers:

```js
import { TephroClient } from "tephro";
const mem = new TephroClient({ url: "http://127.0.0.1:7701" });
```

Other client calls: `recall`, `remember`, `get`, `forget`, `tools` and `handleToolCall` (memory as LLM tools), `forTenant` (one vault per user). Types are included.

## Command line

```bash
npx tephro mcp ./vault        # MCP server over stdio
npx tephro server ./vault     # HTTP server on 127.0.0.1:7701
npx tephro --help             # CLI: recall, import, stats, ...
```

## Settings

| Variable | Effect |
|---|---|
| `TEPHRO_BIN_DIR` | Use binaries you already have instead of downloading them |
| `TEPHRO_MODEL` | Embedding model directory |
| `TEPHRO_OFFLINE=1` | Never download the model |
| `TEPHRO_HOME` | Cache directory for binaries and model |
| `TEPHRO_TOKEN` | Server requires `Authorization: Bearer <token>` |

Platforms: Linux (x64, arm64), macOS (Apple Silicon, Intel), Windows x64. Elsewhere, run `cargo install tephro` and set `TEPHRO_BIN_DIR`.

More: https://github.com/spiffelight/tephro
