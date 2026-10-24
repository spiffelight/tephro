// Using Mneme from JavaScript / TypeScript (Node 18+, Electron, Tauri, a browser extension
// talking to localhost): start `mneme-server <vault>` and call it over HTTP.
//
//   mneme-server ./vault --model ./models/potion-base-8M --port 7701
//   node examples/http_client.js

const MNEME = "http://127.0.0.1:7701/v1/";

async function mneme(op, args = {}) {
  const r = await fetch(MNEME + op, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args) });
  const body = await r.json();
  if (!r.ok) throw new Error(body.error);
  return body;
}

async function main() {
  const conv = "demo";
  await mneme("remember", { title: "Dog", body: "The user's dog is a beagle called Pixel." });

  // Every turn: memory block for the system prompt...
  const user = "Pixel chewed my shoe again";
  const ctx = await mneme("context", { conv, turns: [{ role: "user", text: user }] });
  console.log(ctx.block);

  // ...your LLM call goes here, with ctx.block in the system prompt...
  const reply = "Oh no, not again! Beagles and shoes...";

  // ...then log the exchange (and optionally run extract_prompt / apply_extraction with your LLM).
  await mneme("log", { conv, turns: [{ role: "user", text: user }, { role: "assistant", text: reply }] });

  // Tools for function calling (OpenAI format):
  const tools = await (await fetch(MNEME + "openai_tools")).json();
  console.log(tools.map((t) => t.function.name));
}

main();
