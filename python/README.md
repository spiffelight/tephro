# tephro

Fast, local long-term memory for AI assistants, agents, companions, and chat apps.
Python bindings for [Tephro](../README.md): the Rust engine runs in-process on CPU,
thread-safely and releasing the GIL, so nothing leaves the machine.

```python
from tephro import Memory

with Memory("my-vault", user_name="Sam", assistant_name="Nova") as mem:
    ctx = mem.context("conv-1", [{"role": "user", "content": "how did the interview go?"}])
    system_prompt = PERSONA + "\n\n" + ctx.block       # memory for this turn
    reply = my_llm(system_prompt, messages)
    mem.after_turn("conv-1", user_text, reply, llm=my_llm_text)  # log + save new facts
```

See the [main README](../README.md) for the full API, Obsidian mode, multi-tenant HTTP
server, MCP server, and benchmark results.
