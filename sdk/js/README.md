# `tephro-client` (JavaScript / TypeScript SDK)

Zero-dependency typed client for `tephro-server` (Node 18+, Bun, Deno, Electron, Tauri, and browsers).

## Quickstart

Start `tephro-server`:

```bash
# Single vault:
tephro-server ./my-vault --port 7701 --cors "*"

# Multi-tenant (isolated vault per user, one shared 30 MB model in RAM):
tephro-server --tenants-dir ./tenants --port 7701
```

Use from TypeScript / JavaScript:

```ts
import { TephroClient } from "./sdk/js/index.mjs";

const mem = new TephroClient({
  url: "http://127.0.0.1:7701",
  userName: "Sam",
  assistantName: "Nova",
});

export async function chatTurn(conv: string, history: any[], userText: string) {
  // 1. Retrieve relevant facts, living entity profiles, and past episodes:
  const ctx = await mem.context(conv, [...history, { role: "user", content: userText }]);

  const reply = await callMyLlm({
    system: `${SYSTEM_PROMPT}\n\n${ctx.block}`,
    messages: [...history, { role: "user", content: userText }],
  });

  // 2. Log the exchange (and optionally extract durable facts / entity profile updates):
  await mem.afterTurn(conv, userText, reply, {
    llm: (prompt) => callMyLlmJson(prompt),
  });

  return reply;
}

// Multi-tenant per-user scoping:
const aliceMem = mem.forTenant("user_alice");
```
