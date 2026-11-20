"""
Run the blind questions through any vision model with an OpenAI-compatible API.
Works with: OpenAI, Google Gemini, OpenRouter (one key -> many vendors), local Ollama, and
organiser-provided endpoints (if OpenAI-compatible).

Setup:
  1. Copy pilot/models.example.json -> pilot/models.json and enable the models you want.
  2. Put keys in pilot/.env (never commit it), e.g.  GEMINI_API_KEY=...   OPENROUTER_API_KEY=...
Usage:
  python run_models.py out2                 # all enabled models
  python run_models.py out2 --only qwen-local --limit 10
Writes out2/results_vision_<name>.json (resumable: already-answered ids are skipped).
No third-party packages needed.
"""
import argparse, base64, json, os, re, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
SYSTEM = ("You are answering questions about a single document image. Use only what is visible in the image. "
          "Reply with JSON only: {\"answer\": \"...\", \"confidence\": 0.0-1.0}. Answers must be short: Yes/No, "
          "a number without commas or currency, a name, an ID, or a comma-separated list. If the image does not "
          "let you determine the answer, answer CANNOT_DETERMINE.")


def load_env():
    f = HERE / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


_BR = {}


def ask_bedrock(cfg, img_paths, question, retries=4):
    """AWS Bedrock Converse API: one request shape for Claude, Nova, GPT, Grok, Kimi... on Bedrock.
    Auth: AWS_BEARER_TOKEN_BEDROCK (Bedrock API key) or normal AWS credentials; region from AWS_REGION."""
    import boto3, botocore
    region = cfg.get("region") or os.environ.get("AWS_REGION", "us-east-1")
    if region not in _BR:
        _BR[region] = boto3.client("bedrock-runtime", region_name=region,
                                   config=botocore.config.Config(read_timeout=300, retries={"max_attempts": 2}))
    client = _BR[region]
    content = [{"text": question if len(img_paths) == 1 else
                f"The document has {len(img_paths)} pages, attached in order. {question}"}]
    for p in img_paths:
        fmt = "jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "png"
        content.append({"image": {"format": fmt, "source": {"bytes": p.read_bytes()}}})
    kw = dict(modelId=cfg["model"], messages=[{"role": "user", "content": content}],
              system=[{"text": cfg.get("_system", SYSTEM)}],
              inferenceConfig={"maxTokens": cfg.get("max_tokens", 300), "temperature": 0})
    for attempt in range(retries):
        try:
            r = client.converse(**kw)
            text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
            u = r.get("usage", {})
            return parse(text), text, {"prompt_tokens": u.get("inputTokens", 0), "completion_tokens": u.get("outputTokens", 0)}
        except botocore.exceptions.ClientError as e:
            code, msg = e.response["Error"]["Code"], e.response["Error"].get("Message", "")
            if code == "ValidationException" and "temperature" in msg.lower() and "temperature" in kw["inferenceConfig"]:
                kw["inferenceConfig"].pop("temperature"); continue          # some models reject temperature
            if code in ("ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException") and attempt < retries - 1:
                time.sleep(8 * (attempt + 1)); continue
            return {"answer": f"ERROR {code}", "confidence": None}, f"{code}: {msg}", {}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(4); continue
            return {"answer": f"ERROR {type(e).__name__}", "confidence": None}, str(e), {}


def ask(cfg, img_paths, question, retries=3):
    """img_paths: one Path or a list (multi-page document, sent in page order)."""
    if not isinstance(img_paths, list):
        img_paths = [img_paths]
    if cfg.get("provider") == "bedrock":
        return ask_bedrock(cfg, img_paths, question)
    parts = [{"type": "text", "text": question if len(img_paths) == 1 else
              f"The document has {len(img_paths)} pages, attached in order. {question}"}]
    for p in img_paths:
        mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        parts.append({"type": "image_url", "image_url": {
            "url": f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"}})
    body = {"model": cfg["model"], "temperature": 0, "max_tokens": cfg.get("max_tokens", 300),
            "messages": [{"role": "system", "content": cfg.get("_system", SYSTEM)}, {"role": "user", "content": parts}]}
    if "openrouter.ai" in cfg["base_url"]:
        body["usage"] = {"include": True}                     # returns exact USD cost per call
        # cap hidden reasoning: thinking models otherwise eat the output budget, and OpenRouter reserves
        # credit for max_tokens up-front (large caps x parallel calls -> 402 on small keys)
        body["reasoning"] = cfg.get("reasoning_cfg", {"max_tokens": 1000})
    headers = {"Content-Type": "application/json"}
    if cfg.get("key_env"):
        key = os.environ.get(cfg["key_env"])
        if not key:
            raise SystemExit(f"[{cfg['name']}] missing env var {cfg['key_env']} (put it in pilot/.env)")
        headers["Authorization"] = f"Bearer {key}"
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), headers)
            with urllib.request.urlopen(req, timeout=cfg.get("timeout", 120)) as r:
                data = json.loads(r.read())
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            return parse(text), text, usage
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(5 * (attempt + 1)); continue
            return {"answer": f"ERROR {e.code}", "confidence": None}, msg, {}
        except Exception as e:  # network / timeout
            if attempt < retries - 1:
                time.sleep(3); continue
            return {"answer": f"ERROR {type(e).__name__}", "confidence": None}, str(e), {}


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            return {"answer": str(j.get("answer", "")).strip(), "confidence": j.get("confidence")}
        except json.JSONDecodeError:
            pass
    return {"answer": text.strip().splitlines()[0][:80] if text.strip() else "", "confidence": None,
            "format_error": True}


BATCH_SYSTEM = ("You are reviewing a scanned or photographed multi-page document. Use only what is visible in the pages. "
                "Answer every numbered question. Reply with JSON only: {\"answers\": [{\"id\": \"...\", \"answer\": \"...\", "
                "\"confidence\": 0.0-1.0}, ...]}. Answers must be short: Yes/No, a number without commas or currency, "
                "a label, a date, or a comma-separated list. Use CANNOT_DETERMINE only if the pages do not let you decide.")


def run_batched(cfg, out, qs, res_f, done):
    """One call per document: all of its questions together (5x fewer image tokens)."""
    groups = {}
    for q in qs:
        groups.setdefault(tuple(q["images"]), []).append(q)
    todo = [(imgs, g) for imgs, g in groups.items()
            if any(q["id"] not in done or str(done[q["id"]]["answer"]).startswith("ERROR") for q in g)]
    print(f"[{cfg['name']}] {len(todo)} documents to ask ({len(groups) - len(todo)} cached)")
    cost = {"usd": 0.0, "in": 0, "out": 0}
    c2 = dict(cfg, _system=BATCH_SYSTEM, max_tokens=cfg.get("max_tokens", 2500))

    def work(item):
        imgs, g = item
        qtext = "\n".join(f"[{q['id']}] {q['question']}" for q in g)
        _, raw, usage = ask(c2, [out / "blind" / n for n in imgs], "Questions:\n" + qtext)
        cost["usd"] += float(usage.get("cost") or 0); cost["in"] += usage.get("prompt_tokens", 0)
        cost["out"] += usage.get("completion_tokens", 0)
        got = {}
        m = re.search(r"\{.*\}", raw or "", re.S)
        if m:
            try:
                j = json.loads(m.group(0))
                ans = j.get("answers", j) if isinstance(j, dict) else j
                if isinstance(ans, dict):                       # {"q000": "Yes", ...} or {"q000": {...}}
                    ans = [dict(v, id=k) if isinstance(v, dict) else {"id": k, "answer": v} for k, v in ans.items()]
                for i, a in enumerate(ans if isinstance(ans, list) else []):
                    if isinstance(a, dict):
                        got[str(a.get("id"))] = a
                    elif i < len(g):                            # bare list of answers, in question order
                        got[g[i]["id"]] = {"answer": a}
            except (json.JSONDecodeError, AttributeError, TypeError):
                pass
        return [{"id": q["id"], "answer": str(got.get(q["id"], {}).get("answer", "ERROR parse" if not got else "")).strip(),
                 "confidence": got.get(q["id"], {}).get("confidence"), "raw": (raw or "")[:200]} for q in g]

    with ThreadPoolExecutor(cfg.get("concurrency", 4)) as ex:
        for i, rows in enumerate(ex.map(work, todo), 1):
            for r in rows:
                done[r["id"]] = r
            res_f.write_text(json.dumps(list(done.values()), indent=1))
            print(f"  {i}/{len(todo)} docs  cost=${cost['usd']:.4f}  tok in={cost['in']} out={cost['out']}")
    return cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-by-file", action="store_true", help="ask all questions of a document in one call")
    args = ap.parse_args()
    load_env()
    out = HERE / args.outdir
    qs = json.loads((out / "blind" / "questions.json").read_text())[: args.limit]
    cfgs = json.loads((HERE / "models.json").read_text())
    for cfg in cfgs:
        if not cfg.get("enabled") or (args.only and cfg["name"] not in args.only):
            continue
        res_f = out / f"results_vision_{cfg['name']}.json"
        done = {r["id"]: r for r in json.loads(res_f.read_text())} if res_f.exists() else {}
        if args.batch_by_file:
            c = run_batched(cfg, out, qs, res_f, done)
            print(f"[{cfg['name']}] total cost ${c['usd']:.4f}")
            continue
        todo =[q for q in qs if q["id"] not in done or str(done[q["id"]]["answer"]).startswith("ERROR")]
        print(f"[{cfg['name']}] {len(todo)} to ask ({len(done)} cached)")
        tok = {"in": 0, "out": 0}

        def work(q):
            imgs = [out / "blind" / n for n in q["images"]] if "images" in q else out / "blind" / q["image"]
            p, raw, usage = ask(cfg, imgs, q["question"])
            tok["in"] += usage.get("prompt_tokens", 0); tok["out"] += usage.get("completion_tokens", 0)
            return {"id": q["id"], **p, "raw": raw[:300]}

        with ThreadPoolExecutor(cfg.get("concurrency", 4)) as ex:
            for i, r in enumerate(ex.map(work, todo), 1):
                done[r["id"]] = r
                if i % 10 == 0 or i == len(todo):
                    res_f.write_text(json.dumps(list(done.values()), indent=1))
                    print(f"  {i}/{len(todo)}  tokens in={tok['in']} out={tok['out']}")
        res_f.write_text(json.dumps(list(done.values()), indent=1))


if __name__ == "__main__":
    sys.exit(main())
