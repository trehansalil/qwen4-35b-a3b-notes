"""E1-E3 on the Mac: start llama-server per config, time fixed prompts, record memory.

Runs on the Mac with the system python3 (stdlib only):
    python3 run_mac.py check
    python3 run_mac.py smoke
    python3 run_mac.py e1|e2|e3|e4
Refuses to start while another model job is running (one GPU job at a time).
"""

import json
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import common

BENCH = Path.home() / "qwen4-bench"
SERVER = BENCH / "llama.cpp/build/bin/llama-server"
MODEL = BENCH / "models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
DRAFT = BENCH / "models/mtp-Qwen4-35B-A3B-Q8_0.gguf"
RESULTS = Path(__file__).parent / "results"
PORT = 8099
SEED = 42
N_PREDICT = 256
BUSY = r"scripts/conv_run\.py|llama-(server|bench|cli)|mlx_lm|mlx_vlm"

# Self-written prompts, so nothing here depends on a licence or on private text.
PROMPTS = {
    "code": [
        "Write a Python class for an LRU cache with get and put in O(1), then unit tests.",
        "Write a Python function that merges overlapping intervals, with type hints and tests.",
        "Write a binary heap in Python with push, pop and heapify, with docstrings.",
    ],
    "prose": [
        "Explain to a new engineer why a database index speeds up reads and slows down writes.",
        "Describe how a suspension bridge carries its load, in plain English.",
        "Explain why the sky is blue and why sunsets are red.",
    ],
}


def other_jobs():
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    jobs = [line.strip()[:160] for line in ps.splitlines() if re.search(BUSY, line)]
    lms = Path.home() / ".lmstudio/bin/lms"
    if lms.exists():
        out = subprocess.run([str(lms), "ps"], capture_output=True, text=True).stdout
        jobs += ["LM Studio loaded: " + l.split()[0] for l in out.splitlines() if l.strip() and not l.startswith("IDENTIFIER")]
    return jobs


LMS_LOG_DIR = Path.home() / ".lmstudio/server-logs"


def lms_requests():
    """Count of model requests LM Studio has logged so far (all days), or None if unreadable."""
    try:
        return sum(f.read_text(errors="ignore").count("Running chat completion")
                   for f in LMS_LOG_DIR.glob("*/*.log"))
    except OSError:
        return None


def lms_loaded():
    lms = Path.home() / ".lmstudio/bin/lms"
    if not lms.exists():
        return []
    out = subprocess.run([str(lms), "ps"], capture_output=True, text=True).stdout
    return [l.split()[0] for l in out.splitlines() if l.strip() and not l.startswith("IDENTIFIER")]


def lazy_line_count(log):
    """Number of 'lazy read enabled' lines in a server log: proves lazy mode engaged."""
    return len(re.findall(r"lazy read enabled", Path(log).read_text(errors="ignore")))


def footprint_gb(pid):
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    return parse_footprint(out)


def parse_footprint(text):
    m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", text)
    if not m:
        return None
    scale = {"KB": 1 / 1024 ** 2, "MB": 1 / 1024, "GB": 1}
    return round(float(m.group(1)) * scale[m.group(2)], 3)


def rss_gb(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return round(int(out.stdout.strip() or 0) / 1024 ** 2, 3)


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", out).group(1))


def post(path, body, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, name, extra, ctx=8192):
        self.name = name
        self.args = [str(SERVER), "-m", str(MODEL), "-c", str(ctx), "--parallel", "1",
                     "--reasoning", "off", "--port", str(PORT), "--cache-ram", "0",
                     "-lv", "4"] + extra  # -lv 4 shows the "lazy read enabled" line
        self.log = RESULTS / "logs" / f"{name}.log"

    def __enter__(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.swap_before = swap_used_mb()
        self.lms_requests_before = lms_requests()
        start = time.time()
        self.handle = self.log.open("w")
        self.proc = subprocess.Popen(self.args, stdout=self.handle, stderr=subprocess.STDOUT)
        try:
            while True:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited, see {self.log}")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).read()
                    break
                except (urllib.error.URLError, OSError):
                    if time.time() - start > 900:
                        raise RuntimeError("server not healthy after 900 s")
                    time.sleep(1)
        except BaseException:
            self.__exit__()
            raise
        self.load_s = round(time.time() - start, 1)
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.handle.close()

    def stats(self):
        return {
            "load_s": self.load_s,
            "footprint_gb": footprint_gb(self.proc.pid),
            "rss_gb": rss_gb(self.proc.pid),
            "swap_delta_mb": round(swap_used_mb() - self.swap_before, 1),
            # clean = no LM Studio model loaded and no new LM Studio request during this config
            "lms_loaded": lms_loaded(),
            "lms_new_requests": (None if self.lms_requests_before is None
                                 else lms_requests() - self.lms_requests_before),
            "lazy_read_lines": lazy_line_count(self.log),
        }

    def ask(self, prompt, n_predict=N_PREDICT):
        r = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n_predict, "temperature": 0, "seed": SEED, "cache_prompt": False,
        })
        t = r["timings"]
        keep = ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second",
                "draft_n", "draft_n_accepted", "cache_n")
        return {k: t[k] for k in keep if k in t}


def long_prompt(approx_tokens):
    """Non-repeating source text (llama.cpp C++), roughly 3.5 characters per token."""
    want = int(approx_tokens * 3.5)
    text = []
    size = 0
    for f in sorted((BENCH / "llama.cpp/src").glob("*.cpp")):
        chunk = f.read_text(errors="ignore")
        text.append(chunk)
        size += len(chunk)
        if size >= want:
            break
    return "Name three functions in this code.\n\n" + "".join(text)[:want]


def summarise(rows):
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        item = {
            "n": len(sub),
            "decode_tps_median": round(statistics.median(r["predicted_per_second"] for r in sub), 2),
            "prefill_tps_median": round(statistics.median(r["prompt_per_second"] for r in sub), 2),
        }
        drafted = sum(r.get("draft_n", 0) for r in sub)
        if drafted:
            item["acceptance"] = round(sum(r.get("draft_n_accepted", 0) for r in sub) / drafted, 3)
        out[kind] = item
    return out


def run_prompts(server, reps=3, long_tokens=4096):
    server.ask("Say hello.", n_predict=8)  # warm-up, discarded
    rows = []
    for rep in range(reps):
        for kind, prompts in PROMPTS.items():
            for i, p in enumerate(prompts):
                rows.append({"kind": kind, "prompt_id": i, "rep": rep, **server.ask(p)})
        if long_tokens:
            rows.append({"kind": "long", "prompt_id": 0, "rep": rep,
                         **server.ask(long_prompt(long_tokens), n_predict=64)})
    return rows


def save(name, configs):
    RESULTS.mkdir(exist_ok=True)
    build = subprocess.run([str(SERVER), "--version"], capture_output=True, text=True)
    mac = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"],
                         capture_output=True, text=True).stdout.split("\n")
    out = {
        "experiment": name, "seed": SEED, "temperature": 0, "env": common.env(),
        "llama_cpp": (build.stdout + build.stderr).strip(), "chip": mac[0],
        "ram_bytes": int(mac[1]), "model": MODEL.name, "configs": configs,
    }
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1))


def run(name, plan, **prompt_args):
    configs = []
    for cfg_name, extra, ctx in plan:
        with Server(f"{name}-{cfg_name}", extra, ctx) as s:
            before = s.stats()
            rows = run_prompts(s, **prompt_args)
            after = s.stats()
        cfg = {"name": cfg_name, "args": s.args[1:], "ctx": ctx, "after_load": before,
               "after_prompts": after, "summary": summarise(rows), "rows": rows}
        configs.append(cfg)
        save(name, configs)  # save after every config, so a crash keeps the earlier ones
        print(cfg_name, json.dumps({"after_prompts": after, "summary": cfg["summary"]}), flush=True)


def gsm_number(text):
    """First number after the last 'Answer:' (fallback: last number in the text), commas removed."""
    tail = text.split("Answer:")[-1] if "Answer:" in text else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    if not nums:
        return None
    return nums[0 if "Answer:" in text else -1].replace(",", "").rstrip(".")


def gsm_ok(pred, gold):
    try:
        return pred is not None and abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def run_gsm(name, plan, n=100):
    """E4: first n GSM8K test questions, zero-shot, temperature 0. Small check, not a benchmark."""
    data = [json.loads(l) for l in (Path(__file__).parent / "data/gsm8k_test_first100.jsonl")
            .read_text().splitlines()][:n]
    configs, base = [], None
    for cfg_name, extra, ctx in plan:
        with Server(f"{name}-{cfg_name}", extra, ctx) as s:
            before = s.stats()
            s.ask("Say hello.", n_predict=8)
            rows = []
            for i, d in enumerate(data):
                prompt = (d["question"] + "\n\nSolve step by step. End with a final line "
                          "of the form 'Answer: <number>'.")
                r = post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": prompt}], "max_tokens": 700,
                    "temperature": 0, "seed": SEED, "cache_prompt": False})
                text = r["choices"][0]["message"]["content"] or ""
                gold = d["answer"].split("####")[-1].strip().replace(",", "")
                pred = gsm_number(text)
                t = r["timings"]
                rows.append({"i": i, "gold": gold, "pred": pred, "ok": gsm_ok(pred, gold),
                             "text": text, "finish": r["choices"][0].get("finish_reason"),
                             "predicted_n": t["predicted_n"],
                             "decode_tps": round(t["predicted_per_second"], 2)})
            after = s.stats()
        if base is None:
            base = [r["text"] for r in rows]
        cfg = {"name": cfg_name, "args": s.args[1:], "ctx": ctx, "after_load": before,
               "after_prompts": after, "n": len(rows),
               "correct": sum(r["ok"] for r in rows),
               "no_answer": sum(r["pred"] is None for r in rows),
               "truncated": sum(r["finish"] == "length" for r in rows),
               "identical_to_first_config": sum(r["text"] == b for r, b in zip(rows, base)),
               "decode_tps_median": round(statistics.median(r["decode_tps"] for r in rows), 2),
               "rows": rows}
        configs.append(cfg)
        save(name, configs)
        print(cfg_name, {k: v for k, v in cfg.items() if k not in ("rows", "args")}, flush=True)


def table(lazy, load="mmap"):
    return ["--lazy-mode", lazy, "--load-mode", load, "-ot", "per_layer_token_embd=CPU"]


def mtp(depth):
    return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(depth), "-md", str(DRAFT)]


def main(what):
    jobs = other_jobs()
    if what == "check":
        print("\n".join(jobs) or "free")
        return 0
    if jobs:
        print("Mac is busy, not starting:\n" + "\n".join(jobs))
        return 2
    if what == "smoke":
        run("smoke", [("lazy", table("on"), 8192)], reps=1, long_tokens=0)
    elif what == "e1":
        run("e1", [("lazy-on", table("on"), 8192), ("lazy-off", table("off"), 8192),
                   ("lazy-off-nommap", table("off", "none"), 8192)])
    elif what == "e2":
        run("e2", [("depth-0", table("on"), 8192)]
            + [(f"depth-{d}", table("on") + mtp(d), 8192) for d in (1, 2, 3)], long_tokens=0)
    elif what == "e3":
        for ctx in (8192, 32768, 131072, 262144):
            run(f"e3-{ctx}", [(f"ctx-{ctx}", table("on"), ctx)], reps=1,
                long_tokens=int(ctx * 0.75))
    elif what == "e4":
        run_gsm("e4", [("lazy-on", table("on"), 8192), ("lazy-off", table("off"), 8192),
                       ("depth-1", table("on") + mtp(1), 8192)])
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
