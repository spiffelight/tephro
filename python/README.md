# mneme-memory

Local, fast long-term memory for AI companions and chat apps. Python bindings for
[Mneme](../README.md): the Rust engine runs in-process, nothing leaves the machine.

```python
from mneme import Memory

with Memory("my-vault", user_name="Sam", assistant_name="Nova") as mem:
    ctx = mem.context("conv-1", [{"role": "user", "content": "how did the interview go?"}])
    system_prompt = PERSONA + "\n\n" + ctx.block       # memory for this turn
    reply = my_llm(system_prompt, messages)
    mem.after_turn("conv-1", user_text, reply, llm=my_llm_text)  # log + save new facts
```

See the main README for the full API and the companion integration guide.
