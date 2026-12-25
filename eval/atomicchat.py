"""Local-only AtomicChat adapter. Requires psutil only for a live run."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

LAUNCHER = "run-qwen4-iq2xs-turbo-32k.bat"
OPTIONS = dict(model="qwen4-iq2xs", temperature=0, seed=44, max_tokens=96,
               chat_template_kwargs={"enable_thinking": False}, stop=["\n"])


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(launcher):
    launcher = Path(launcher).resolve(strict=True)
    text = launcher.read_text(encoding="utf-8-sig")
    match = re.search(r'(?im)^set "MODEL=([^"]+)"', text)
    if launcher.name.lower() != LAUNCHER or not match or "--lazy-mode on" not in text:
        raise ValueError("Expected the AtomicChat lazy 32K launcher")
    model = Path(match[1])
    prefix, count = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", model.name).groups()
    files = [model.with_name(f"{prefix}-{i:05d}-of-{count}.gguf") for i in range(1, int(count) + 1)]
    exe = shutil.which("llama-server.exe", path=str(launcher.parent) + os.pathsep + os.environ["PATH"])
    if not exe or not files:
        raise ValueError("Missing server executable or model shards")
    return dict(launcher=file_digest(launcher), server=file_digest(exe),
                shards={p.name: file_digest(p) for p in files}, options=OPTIONS)


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Local model server attempted a redirect")


def request(route, payload=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())
    req = urllib.request.Request("http://127.0.0.1:8080/" + route,
                                 json.dumps(payload).encode() if payload else None,
                                 {"Content-Type": "application/json"})
    with opener.open(req, timeout=180 if payload else 2) as response:
        return json.load(response)


def stop(process, psutil):
    with contextlib.suppress(psutil.NoSuchProcess):
        if process.is_running():
            process.terminate()
            process.wait(15)


@contextlib.contextmanager
def server(launcher, run, fingerprint):
    import psutil

    def listeners():
        return [c.pid for c in psutil.net_connections("tcp")
                if c.laddr.port == 8080 and c.status == "LISTEN"]

    if listeners():
        raise RuntimeError("Port 8080 occupied. Leaving the existing server untouched.")
    if os.name != "nt":
        raise RuntimeError("AtomicChat batch launcher requires Windows")
    with (run / "server.log").open("ab") as log:
        proc = psutil.Popen(["cmd.exe", "/d", "/c", launcher.name], cwd=launcher.parent,
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)
        worker = None
        try:
            print("launcher PID", proc.pid, flush=True)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Launcher exited. See server.log")
                if worker is None:
                    for child in proc.children():
                        if child.name().lower() == "llama-server.exe":
                            worker = child
                            print("worker PID", worker.pid, flush=True)
                            args = worker.cmdline()
                            if (file_digest(worker.exe()) != fingerprint["server"]
                                    or OPTIONS["model"] not in args or "--lazy-mode" not in args
                                    or "32768" not in args or "127.0.0.1" not in args):
                                raise RuntimeError("Unexpected server identity or configuration")
                            break
                if worker and listeners() == [worker.pid]:
                    try:
                        if request("health").get("status") == "ok":
                            break
                    except OSError:
                        pass
                time.sleep(1)
            else:
                raise TimeoutError("Model did not become ready. See server.log")

            def generate(system, user):
                if not worker.is_running() or listeners() != [worker.pid]:
                    raise RuntimeError("Lost ownership of server")
                body = dict(OPTIONS, messages=[dict(role="system", content=system),
                                               dict(role="user", content=user)])
                start = time.perf_counter()
                response = request("v1/chat/completions", body)
                elapsed = time.perf_counter() - start
                choice = response["choices"][0]
                usage = response["usage"]
                output = usage["completion_tokens"]
                return dict(text=choice["message"]["content"].strip(), finish=choice["finish_reason"],
                            tokens=usage["prompt_tokens"], output=output, elapsed=elapsed,
                            output_tps=response.get("timings", {}).get("predicted_per_second"),
                            rss=worker.memory_info().rss, free_ram=psutil.virtual_memory().available)

            yield generate
        finally:
            # Only the recorded child and its own launcher are ours.
            try:
                if worker:
                    stop(worker, psutil)
            finally:
                stop(proc, psutil)
                proc.wait(15)
            if worker and (worker.is_running() or worker.pid in listeners()):
                raise RuntimeError(f"Check server PID {worker.pid}, unload not verified")
            print("Local launcher and server stopped", flush=True)

