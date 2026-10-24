"""A complete local companion with long-term memory, in about 60 lines.

Works with any OpenAI-compatible chat endpoint: Ollama, LM Studio, llama.cpp's server,
vLLM, or a hosted API such as DeepSeek.

    pip install mneme-memory
    python examples/companion.py --base-url http://localhost:11434/v1 --model llama3.1

    # hosted: set the key in the environment first
    python examples/companion.py --base-url https://api.deepseek.com --model deepseek-flash --key-env DEEPSEEK_API_KEY

Type to chat; Ctrl+C or an empty line quits. Memories live in ./companion-vault as
Markdown notes you can read and edit.
"""
import argparse, json, os, urllib.request, uuid

from mneme import Memory

PERSONA = ("You are Nova, the user's warm, attentive companion. Reply in a few natural sentences. "
           "Never invent shared history: if you don't find a memory and it matters, say so.")


def chat(base, model, key, messages, tools=None, json_mode=False):
    body = {"model": model, "messages": messages, "temperature": 0.6}
    if tools:
        body["tools"] = tools
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="llama3.1")
    ap.add_argument("--key-env", default=None, help="environment variable holding the API key, if any")
    ap.add_argument("--vault", default="companion-vault")
    ap.add_argument("--name", default="User", help="your name, as it should appear in memories")
    a = ap.parse_args()
    key = os.environ.get(a.key_env, "") if a.key_env else ""
    llm_text = lambda prompt: chat(a.base_url, a.model, key, [{"role": "user", "content": prompt}], json_mode=True)["content"]
    conv, history = uuid.uuid4().hex[:8], []

    with Memory(a.vault, user_name=a.name, assistant_name="Nova") as mem:
        while (user := input("you> ").strip()):
            # 1. Before the reply: what does memory have for this turn?
            ctx = mem.context(conv, history + [{"role": "user", "content": user}])
            msgs = [{"role": "system", "content": PERSONA + "\n\n" + mem.instructions + "\n\n" + ctx.block}] + history[-20:] + \
                   [{"role": "user", "content": user}]
            # 2. The reply, with memory tools available (search again, save, correct, forget).
            for _ in range(6):
                msg = chat(a.base_url, a.model, key, msgs, tools=mem.tools())
                msgs.append(msg)
                if not msg.get("tool_calls"):
                    break
                for tc in msg["tool_calls"]:
                    out = mem.handle_tool_call(tc["function"]["name"], tc["function"]["arguments"], conv=conv)
                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            reply = msg.get("content") or ""
            print("nova>", reply)
            # 3. After the reply: log the exchange and let the LLM pick facts worth keeping.
            mem.after_turn(conv, user, reply, llm=llm_text)
            history += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
