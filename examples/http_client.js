// Using Tephro from JavaScript / TypeScript (Node 18+, Electron, Tauri, or a browser app
// with `--cors "*"`): start `tephro-server <vault>` and use `TephroClient` from `sdk/js/`.
//
//   tephro-server ./vault --port 7701
//   # or multi-tenant: tephro-server --tenants-dir ./tenants --port 7701
//   node examples/http_client.js

import { TephroClient } from "../sdk/js/index.mjs";

async function main() {
  const mem = new TephroClient({
    url: "http://127.0.0.1:7701",
    userName: "Sam",
    assistantName: "Nova",
  });

  const conv = "demo";
  await mem.remember("Dog", "Sam's dog is a beagle called Pixel.");

  // 1. Every turn: get the memory block for the system prompt...
  const user = "Pixel chewed my shoe again";
  const ctx = await mem.context(conv, [{ role: "user", content: user }]);
  console.log(ctx.block);

  // ...your LLM call goes here, with ctx.block in the system prompt...
  const reply = "Oh no, not again! Beagles and shoes...";

  // 2. Log the exchange (pass `{ llm }` to also extract durable facts & living entity cards).
  await mem.afterTurn(conv, user, reply);

  // Tools for function calling (OpenAI format):
  const tools = await mem.tools("openai");
  console.log(tools.map((t) => t.function.name));
}

main();
