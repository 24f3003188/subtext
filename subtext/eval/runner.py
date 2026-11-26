"""Evaluation runner: blind questions -> model answers, with batching, caching and a hard budget.

Protocol (PROMPT_VERSION): one call per captured document carrying all of its questions, temperature 0,
JSON answers. Every call is cached by sha256(model, prompt version, prompt text, image bytes), so reruns
are free and reproducible. Every billed call is appended to a global cost ledger; a run refuses to start
if (spent + estimate) exceeds the cap, and stops submitting once the cap is reached.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .providers import ModelSpec, Response, ask, load_env

PROMPT_VERSION = "v1"
SYSTEM = (
    "You are reviewing a scanned or photographed multi-page health-insurance claim file. Use only what is "
    "visible on the pages. Answer every question. Reply with JSON only, no prose: "
    '{"answers": [{"id": "<question id>", "answer": "<answer>", "confidence": <0.0-1.0>}]}. '
    "Answer formats: number = digits only, no commas or currency; set = comma-separated values or NONE; "
    "bool = Yes or No; enum = one of the listed options, copied exactly; date = DD/MM/YY. "
    "If the pages genuinely do not let you determine an answer, answer CANNOT_DETERMINE."
)
EST_TOKENS_PER_PAGE = 1900  # measured ~1.6-2.3k per A4 page across Bedrock models in pilot 5


def _expand(v):
    if isinstance(v, str):
        return re.sub(r"\$\{([A-Z0-9_]+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), v)
    if isinstance(v, list):
        return [_expand(x) for x in v]
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    return v


class RateLimiter:
    """Sliding 60-second token window per model, so calls stay under a deployment's tokens-per-minute limit."""

    def __init__(self, tpm: int | None):
        self.tpm, self.lock, self.events = tpm, threading.Lock(), []

    def acquire(self, tokens: int) -> None:
        if not self.tpm:
            return
        tokens = min(tokens, self.tpm)
        while True:
            with self.lock:
                now = time.time()
                self.events = [(t, n) for t, n in self.events if now - t < 60]
                if sum(n for _, n in self.events) + tokens <= self.tpm:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.5
            time.sleep(max(0.5, wait))


@dataclass
class EvalConfig:
    models: list[ModelSpec]
    max_usd: float = 35.0
    ledger: Path = Path("runs/ledger.jsonl")
    cache_dir: Path = Path("runs/cache")

    @classmethod
    def load(cls, path) -> EvalConfig:
        """${VAR} in string values is expanded from the environment (after loading .env), so endpoints and
        resource names can live in the git-ignored .env instead of the committed config."""
        load_env()
        d = _expand(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        defaults = {k: d[k] for k in ("aws_profile",) if d.get(k)}
        if d.get("aws_region"):
            defaults["region"] = d["aws_region"]
        models = [ModelSpec(**(defaults | m)) for m in d["models"]]
        b = d.get("budget", {})
        return cls(
            models,
            float(b.get("max_usd", 35.0)),
            Path(b.get("ledger", "runs/ledger.jsonl")),
            Path(d.get("cache_dir", "runs/cache")),
        )


# ----------------------------------------------------------------------------- ledger
@contextmanager
def _file_lock(path: Path, timeout: float = 30.0):
    """Cross-process lock via an exclusive lock file, so parallel `subtext eval` runs (one per model) can share
    one cost ledger without interleaving writes. A lock older than the timeout is treated as stale."""
    lock = path.with_name(path.name + ".lock")
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - t0 > timeout:
                lock.unlink(missing_ok=True)
                t0 = time.time()
            time.sleep(0.005)
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def _ledger_rows(text: str) -> list[dict]:
    """Parse ledger lines; a damaged line (e.g. from an older unlocked parallel write) is skipped, but any whole
    records glued onto one line are still recovered."""
    rows, dec = [], json.JSONDecoder()
    for line in text.splitlines():
        i = 0
        while i < len(line):
            j = line.find("{", i)
            if j < 0:
                break
            try:
                obj, end = dec.raw_decode(line, j)
            except ValueError:
                i = j + 1
                continue
            if isinstance(obj, dict) and "usd" in obj:
                rows.append(obj)
            i = end
    return rows


class Ledger:
    def __init__(self, path: Path, cap: float):
        self.path, self.cap = path, cap
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.lock, _file_lock(self.path):
            return _ledger_rows(self.path.read_text(encoding="utf-8"))

    def spent(self) -> float:
        return sum(r["usd"] for r in self.rows())

    def add(self, model: str, run: str, tin: int, tout: int, usd: float) -> float:
        rec = {
            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model,
            "run": run,
            "in": tin,
            "out": tout,
            "usd": round(usd, 6),
        }
        with self.lock, _file_lock(self.path):
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return self.spent()


class BudgetExceeded(RuntimeError):
    pass


# ----------------------------------------------------------------------------- prompt + parsing
def build_user_prompt(questions: list[dict], n_pages: int) -> str:
    lines = [f"The document has {n_pages} pages, attached in order.", "Questions:"]
    for q in questions:
        hint = q["answer_type"] + (f": {' | '.join(q['options'])}" if q.get("options") else "")
        lines.append(f"[{q['id']}] ({hint}) {q['question']}")
    return "\n".join(lines)


def parse_answers(text: str, ids: list[str]) -> dict[str, dict]:
    """Tolerant JSON extraction: {"answers":[...]}, {"t1": "x"}, or a bare list in question order."""
    got: dict[str, dict] = {}
    m = re.search(r"\{.*\}|\[.*\]", text or "", re.S)
    if not m:
        return got
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return got
    ans = j.get("answers", j) if isinstance(j, dict) else j
    if isinstance(ans, dict):
        ans = [dict(v, id=k) if isinstance(v, dict) else {"id": k, "answer": v} for k, v in ans.items()]
    for i, a in enumerate(ans if isinstance(ans, list) else []):
        if isinstance(a, dict) and a.get("id") is not None:
            got[str(a["id"])] = a
        elif not isinstance(a, dict) and i < len(ids):
            got[ids[i]] = {"answer": a}
    return got


# ----------------------------------------------------------------------------- caching
def _cache_key(m: ModelSpec, system: str, user: str, images: list[Path]) -> str:
    h = hashlib.sha256()
    for part in (m.provider, m.model_id, PROMPT_VERSION, system, user, str(m.max_tokens)):
        h.update(part.encode())
    for p in images:
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


# ----------------------------------------------------------------------------- run
@dataclass
class RunSummary:
    model: str
    docs: int = 0
    called: int = 0
    cached: int = 0
    errors: int = 0
    usd: float = 0.0
    skipped_budget: int = 0
    skipped_auth: int = 0
    notes: list[str] = field(default_factory=list)


AUTH_MARKERS = (
    "accessdenied",
    "expired",
    "unrecognizedclient",
    "invalidsignature",
    "missing env var",
    "not authorized",
    "http 401",
    "http 403",
    "use case details",
    "per day",  # daily token quota: retrying the remaining documents is pointless
    "not available for this account",
)


def is_auth_error(err: str) -> bool:
    e = err.lower()
    return any(k in e for k in AUTH_MARKERS)


def load_blind(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "blind" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]


def group_documents(questions: list[dict]) -> dict[tuple, list[dict]]:
    docs: dict[tuple, list[dict]] = {}
    for q in sorted(questions, key=lambda q: q["id"]):
        docs.setdefault(tuple(q["pages"]), []).append(q)
    return dict(sorted(docs.items()))


def sample_documents(docs: dict[tuple, list[dict]], n: int, seed: int = 0) -> dict[tuple, list[dict]]:
    """A spread-out, deterministic subset of n documents: round-robin over capture profiles, and within each
    capture over claim families, so every capture and family appears before any repeats. The order is fixed
    for a package, so smaller samples are prefixes of larger ones (samples nest)."""
    import random
    import re

    cells: dict[tuple, list[tuple]] = {}
    for k in docs:
        m = re.search(r"(F\d+)-(v\d+)_([a-z]+)\d+_p\d+", Path(k[0]).name)
        fam, var, cap = m.groups() if m else ("?", "?", "?")
        cells.setdefault((cap, fam), []).append((var, k))
    rng = random.Random(seed)
    for v in cells.values():
        v.sort()
        rng.shuffle(v)
    caps = sorted({c for c, _ in cells})
    fams = sorted({f for _, f in cells})
    rng.shuffle(fams)
    order: list[tuple] = []
    while any(cells.values()):
        for f in fams:
            for c in caps:
                if cells.get((c, f)):
                    order.append(cells[(c, f)].pop()[1])
    return {k: docs[k] for k in order[:n]}


def estimate_usd(m: ModelSpec, docs: dict[tuple, list[dict]]) -> float:
    tin = sum(len(pages) * EST_TOKENS_PER_PAGE + 120 * len(qs) for pages, qs in docs.items())
    tout = sum(60 * len(qs) + (m.reasoning_tokens or 0) for qs in docs.values())
    return m.cost(tin, tout)


def evaluate(
    run: Path,
    m: ModelSpec,
    cfg: EvalConfig,
    limit_docs: int | None = None,
    progress=print,
    sample: int | None = None,
) -> RunSummary:
    load_env()
    run = Path(run)
    out_dir = run / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = cfg.cache_dir / m.name
    cache.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(cfg.ledger, cfg.max_usd)
    docs = group_documents(load_blind(run))
    if sample:
        docs = sample_documents(docs, sample)
    if limit_docs:
        docs = dict(list(docs.items())[:limit_docs])
    res_f = out_dir / f"{m.name}.jsonl"
    done = {}
    if res_f.exists():
        for x in res_f.read_text(encoding="utf-8").splitlines():
            r = json.loads(x)
            done[r["id"]] = r
    todo = {k: v for k, v in docs.items() if any(q["id"] not in done or done[q["id"]].get("error") for q in v)}

    s = RunSummary(m.name, docs=len(docs))
    uncached = {
        k: v
        for k, v in todo.items()
        if not (cache / f"{_cache_key(m, SYSTEM, build_user_prompt(v, len(k)), [run / p for p in k])}.json").exists()
    }
    est, spent = estimate_usd(m, uncached), ledger.spent()
    progress(
        f"[{m.name}] {len(docs)} docs, {len(todo)} to run ({len(todo) - len(uncached)} cached); "
        f"estimate ${est:.3f}, spent so far ${spent:.3f} of ${cfg.max_usd:.2f}"
    )
    if m.provider != "fake" and spent + est > cfg.max_usd:
        raise BudgetExceeded(f"estimate ${est:.2f} + spent ${spent:.2f} exceeds cap ${cfg.max_usd:.2f}")

    lock = threading.Lock()
    limiter = RateLimiter(m.tpm)
    abort = threading.Event()  # set on credential/access errors: no point sending the remaining documents

    def work(item):
        pages, qs = item
        images = [run / p for p in pages]
        user = build_user_prompt(qs, len(pages))
        key = _cache_key(m, SYSTEM, user, images)
        cf = cache / f"{key}.json"
        cached = cf.exists()
        if cached:
            resp = Response(**json.loads(cf.read_text(encoding="utf-8")))
            usd = 0.0
        else:
            if abort.is_set():
                return qs, None, "auth", 0.0
            if m.provider != "fake" and ledger.spent() >= cfg.max_usd:
                return qs, None, "budget", 0.0
            limiter.acquire(len(pages) * EST_TOKENS_PER_PAGE + 120 * len(qs) + m.max_tokens // 4)
            resp = ask(m, images, SYSTEM, user)
            if resp.error and is_auth_error(resp.error):
                abort.set()
            usd = m.cost(resp.input_tokens, resp.output_tokens)
            if m.provider != "fake" and (resp.input_tokens or resp.output_tokens):
                ledger.add(m.name, run.name, resp.input_tokens, resp.output_tokens, usd)
            # cache only complete replies: a reply cut off by max_tokens would otherwise be replayed forever
            if not resp.error and parse_answers(resp.text, [q["id"] for q in qs]):
                cf.write_text(json.dumps(resp.__dict__), encoding="utf-8")
        return qs, resp, cached, usd

    with ThreadPoolExecutor(max(1, m.concurrency)) as ex:
        futs = [ex.submit(work, it) for it in todo.items()]
        for i, f in enumerate(as_completed(futs), 1):
            qs, resp, cached, usd = f.result()
            with lock:
                if resp is None:
                    if cached == "auth":
                        s.skipped_auth += 1
                    else:
                        s.skipped_budget += 1
                    continue
                s.cached += cached
                s.called += not cached
                s.usd += usd
                got = parse_answers(resp.text, [q["id"] for q in qs])
                for q in qs:
                    a = got.get(q["id"], {})
                    err = resp.error or (None if a else "parse")
                    s.errors += bool(err)
                    done[q["id"]] = {
                        "id": q["id"],
                        "answer": str(a.get("answer", "")).strip(),
                        "confidence": a.get("confidence"),
                        "error": err,
                        "doc": "|".join(Path(p).name for p in qs[0]["pages"][:1]),
                        "cached": cached,
                        "raw": (resp.text or "")[:300],
                    }
                if i % max(1, len(futs) // 5) == 0 or i == len(futs):
                    progress(f"  {i}/{len(futs)} docs  ${s.usd:.4f} this run")
                    res_f.write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf-8")
    res_f.write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf-8")
    if s.skipped_budget:
        s.notes.append(f"stopped at budget cap: {s.skipped_budget} documents not run")
    if abort.is_set():
        first = next((r["error"] for r in done.values() if r.get("error") and is_auth_error(r["error"])), "")
        s.notes.append(f"stopped early on an access/quota error ({s.skipped_auth} documents not sent): {first[:120]}")
    return s
