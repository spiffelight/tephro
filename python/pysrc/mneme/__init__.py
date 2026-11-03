"""Mneme: local long-term memory for AI companions and chat apps.

Two calls per turn are all a companion needs::

    from mneme import Memory

    mem = Memory("my-vault", user_name="Sam", assistant_name="Nova")

    def chat(conv, history, user_text, llm):
        ctx = mem.context(conv, history + [{"role": "user", "content": user_text}])
        reply = llm(system=PERSONA + "\\n\\n" + ctx.block, messages=history + [{"role": "user", "content": user_text}])
        mem.after_turn(conv, user_text, reply, llm=lambda prompt: llm(messages=[{"role": "user", "content": prompt}]))
        return reply

`context` searches memory for the turn and returns a block for the system prompt;
`after_turn` stores the exchange in the chat log and, given an `llm` callable, lets
that LLM decide which durable facts to save. Everything stays on this machine except
what you send to your own LLM.

Optionally give the model the memory tools too (`mem.tools()` in OpenAI format,
`mem.handle_tool_call(name, arguments)` to run them) so it can search again or save,
correct and forget memories on request.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

from ._mneme import INSTRUCTIONS, Core

__all__ = ["Memory", "Context", "INSTRUCTIONS", "ensure_model", "MnemeError"]

MODEL_REPO = "minishlab/potion-base-8M"
MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors")


class MnemeError(RuntimeError):
    """An operation was refused (bad arguments, unknown id, a vault already open elsewhere)."""


def _cache_dir() -> Path:
    base = os.environ.get("MNEME_HOME") or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache"), "mneme")
    return Path(base)


def ensure_model(path: Optional[Union[str, Path]] = None, quiet: bool = False) -> Path:
    """The embedding model directory: `path`, $MNEME_MODEL, or a cached copy of
    potion-base-8M (about 30 MB, downloaded once from Hugging Face on first use)."""
    if path:
        return Path(path)
    if os.environ.get("MNEME_MODEL"):
        return Path(os.environ["MNEME_MODEL"])
    d = _cache_dir() / "potion-base-8M"
    if all((d / f).exists() for f in MODEL_FILES):
        return d
    d.mkdir(parents=True, exist_ok=True)
    for f in MODEL_FILES:
        if (d / f).exists():
            continue
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{f}"
        if not quiet:
            print(f"mneme: downloading {url} (first run only)", file=sys.stderr)
        tmp = d / (f + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        tmp.replace(d / f)
    return d


@dataclass
class Context:
    """What `Memory.context` found for one turn."""

    block: str
    """Put this in the system prompt for this turn."""
    turn_id: str
    status: str
    none_p: float
    items: list = field(default_factory=list)
    fact_turn_id: Optional[str] = None

    def __str__(self) -> str:
        return self.block


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _turns(messages: Iterable[Any]) -> list:
    """Accept OpenAI-style dicts, {"role", "text"} dicts, or (role, text) pairs; keep user/assistant turns."""
    out = []
    for m in messages:
        if isinstance(m, (tuple, list)):
            role, text = m[0], m[1]
            at = m[2] if len(m) > 2 else None
        else:
            role, text, at = m.get("role"), m.get("content", m.get("text")), m.get("at")
        if role not in ("user", "assistant") or not isinstance(text, str) or not text.strip():
            continue
        t = {"role": role, "text": text}
        if at:
            t["at"] = at if isinstance(at, str) else at.isoformat()
        out.append(t)
    return out


class Memory:
    """One vault (a folder of Markdown notes plus Mneme's index in `.mneme/`).

    One process at a time may open a vault. Use as a context manager, or call `close()`,
    so the last chat turns are written and the index is saved.
    """

    def __init__(self, vault: Union[str, Path], model: Optional[Union[str, Path]] = None,
                 user_name: str = "User", assistant_name: str = "Assistant", watch: bool = True):
        self._core = Core(str(vault), str(ensure_model(model)), user_name, assistant_name, watch)
        self.vault = Path(vault)
        self.user_name, self.assistant_name = user_name, assistant_name
        self._conv_start: dict = {}
        self._since_extract: dict = {}
        self._reservoir_enabled = False

    # -- plumbing -------------------------------------------------------------
    def call(self, op: str, **args) -> Any:
        """Run any operation of `mneme::api` by name (see README)."""
        args = {k: v for k, v in args.items() if v is not None}
        try:
            result = json.loads(self._core.call(op, json.dumps(args, default=str)))
            if op == "configure_experiment":
                self._reservoir_enabled = result["reservoir"]
            return result
        except RuntimeError as e:
            raise MnemeError(str(e)) from None

    def close(self) -> None:
        self._core.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- each turn ------------------------------------------------------------
    def context(self, conv: str, messages: Iterable[Any], mode: str = "full", k: int = 8, as_of: Optional[str] = None,
                context_since: Optional[str] = None, facts: int = 5, chunks: int = 10, neighbours: int = 1) -> Context:
        """Search memory for the latest user message (with the turns before it as context).
        Returns a `Context` whose `.block` goes in the system prompt for this turn.
        `context_since` (ISO time) is when the turns the model still sees began; by default
        the first time this process saw `conv`. Transcript from after it is left out.

        `mode="full"` (default): the top `facts` saved memories plus the top `chunks`
        chat excerpts with `neighbours` before and after each, in full text (most accurate).
        `mode="compact"`: only the top `chunks` chat excerpts (less than half the reading).
        `mode="shortlist"`: `k` short snippets with ids, for a model that picks and `get`s."""
        if context_since is None and as_of is None:
            context_since = self._conv_start.setdefault(conv, _now())
        window = 32 if self._reservoir_enabled else 3
        r = self.call("context", conv=conv, turns=_turns(messages)[-window:], mode=mode, k=k, as_of=as_of, context_since=context_since,
                      facts=facts, chunks=chunks, neighbours=neighbours)
        return Context(r["block"], r["turn_id"], r["status"], r["none_p"], r["items"], r.get("fact_turn_id"))

    def log(self, conv: str, messages: Iterable[Any]) -> list:
        """Add chat turns to the conversation's transcript memory. Returns ids of notes written."""
        turns = _turns(messages)
        if turns:
            self._conv_start.setdefault(conv, turns[0].get("at") or _now())
        return self.call("log", conv=conv, turns=turns)["written"]

    def after_turn(self, conv: str, user: str, assistant: str, llm: Optional[Callable[[str], str]] = None,
                   extract_every: int = 1, window: int = 6, at: Optional[str] = None) -> dict:
        """Log the exchange; with `llm` (prompt in, text out), every `extract_every` turns
        ask it which durable memories to save from the last `window` messages."""
        turns = [{"role": "user", "content": user, "at": at}, {"role": "assistant", "content": assistant, "at": at}]
        out = {"written": self.log(conv, turns), "stored": []}
        hist = self._since_extract.setdefault(conv, [])
        hist.extend(turns)
        del hist[:-window]
        n = self._since_extract.setdefault(conv + "\0n", 0) + 1
        self._since_extract[conv + "\0n"] = n
        if llm is not None and n % max(1, extract_every) == 0:
            out["stored"] = self.extract(hist, llm, as_of=at)
        return out

    def extract(self, messages: Iterable[Any], llm: Callable[[str], str], max: int = 5, as_of: Optional[str] = None) -> list:
        """Have `llm` pick memories worth keeping from `messages` and store them
        (deduplicated; updates supersede the old version). Returns what was stored."""
        prompt = self.call("extract_prompt", turns=_turns(messages), max=max, as_of=as_of,
                           user_name=self.user_name, assistant_name=self.assistant_name)["prompt"]
        answer = llm(prompt)
        try:
            return self.call("apply_extraction", answer=answer, as_of=as_of)["stored"]
        except MnemeError:
            return []  # the LLM did not answer with JSON; skip this turn

    # -- model tools ----------------------------------------------------------
    def tools(self, fmt: str = "openai") -> list:
        """Function-calling schemas: "openai" (OpenAI, DeepSeek, llama.cpp, Ollama) or "mcp"."""
        return self.call("openai_tools" if fmt == "openai" else "tools")

    instructions = INSTRUCTIONS
    """Tool-usage instructions for the model; add them to the system prompt with `tools()`."""

    def handle_tool_call(self, name: str, arguments: Union[str, dict, None], conv: Optional[str] = None) -> str:
        """Run a tool call from the model and return the JSON string to send back as the
        tool message. Errors come back as {"error": ...} so the model can recover."""
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
            if conv and name == "recall":
                args.setdefault("conv", conv)
            return json.dumps(self.call(name, **args), ensure_ascii=False)
        except (MnemeError, json.JSONDecodeError, TypeError) as e:
            return json.dumps({"error": str(e)})

    def recall(self, query: str, **kw) -> dict:
        return self.call("recall", query=query, **kw)

    def get(self, ids: Union[str, list]) -> list:
        return self.call("get", ids=[ids] if isinstance(ids, str) else ids)

    def remember(self, title: str, body: str, **kw) -> dict:
        return self.call("remember", title=title, body=body, **kw)

    def forget(self, id: str) -> dict:
        return self.call("forget", id=id)

    def feedback(self, turn_id: str, **kw) -> dict:
        return self.call("feedback", turn_id=turn_id, **kw)

    def configure_experiment(self, *, stigmergy: bool = False, reservoir: bool = False) -> dict:
        """Enable process-local adaptive ranking; resets prior experimental learning.

        Both switches default off. Call feedback() to teach it; reading alone never learns.
        """
        return self.call("configure_experiment", stigmergy=stigmergy, reservoir=reservoir)

    def drop_log(self, conv: str) -> None:
        """Discard a conversation's not-yet-written turns (a private chat, or a forget request)."""
        self.call("drop_log", conv=conv)

    def flush(self) -> list:
        """Write buffered chat turns now (they are also written on close and on next open)."""
        return self.call("flush")["written"]

    def stats(self) -> dict:
        return self.call("stats")

