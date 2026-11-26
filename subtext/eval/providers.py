"""Model providers behind one interface: ask(model, images, system, user) -> Response.

bedrock   AWS Bedrock Converse API (Claude, Nova, Kimi, ... on Bedrock). Auth: AWS_BEARER_TOKEN_BEDROCK
          (Bedrock API key) or standard AWS credentials. Region from the model entry or AWS_REGION.
openai    any OpenAI-compatible /chat/completions endpoint: OpenRouter, local Ollama, organiser endpoints.
fake      deterministic offline provider for tests and dry runs (answers from the private task file).
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelSpec:
    name: str
    provider: str  # bedrock | openai | fake
    model_id: str
    price_in: float = 0.0  # USD per 1M input tokens
    price_out: float = 0.0  # USD per 1M output tokens
    max_tokens: int = 2000
    concurrency: int = 3
    region: str | None = None
    aws_profile: str | None = None  # AWS CLI profile, e.g. an IAM Identity Center (SSO) profile
    base_url: str | None = None
    key_env: str | None = None
    auth: str | None = None  # "bearer" (OpenAI/OpenRouter) or "api-key" (Azure); default by provider
    api_version: str | None = None  # Azure: appended as ?api-version=...
    reasoning_tokens: int | None = None  # cap hidden reasoning where the API supports it
    enabled: bool = True
    tpm: int | None = None  # deployment tokens-per-minute limit; the runner throttles below it
    extra: dict | None = None

    def cost(self, tin: int, tout: int) -> float:
        return tin / 1e6 * self.price_in + tout / 1e6 * self.price_out


@dataclass
class Response:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


def load_env(path: str | Path = ".env") -> bool:
    """Load KEY=VALUE lines from the project's git-ignored .env into this process's environment.
    Existing environment variables win. Values are never logged or returned."""
    f = Path(path)
    if not f.exists():
        return False
    for line in f.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    return True


def _mime(p: Path) -> str:
    return "jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "png"


# ----------------------------------------------------------------------------- bedrock
_BEDROCK_CLIENTS: dict = {}


def ask_bedrock(m: ModelSpec, images: list[Path], system: str, user: str, retries: int = 4) -> Response:
    import boto3
    import botocore

    profile = m.aws_profile or os.environ.get("AWS_PROFILE")
    key = (profile, m.region or os.environ.get("AWS_REGION"))
    if key not in _BEDROCK_CLIENTS:
        # Credentials come from the standard AWS chain: an SSO/profile session (preferred: short-lived,
        # auto-refreshed, nothing stored in the project), or AWS_BEARER_TOKEN_BEDROCK / env keys if set.
        try:
            session = boto3.Session(profile_name=profile) if profile else boto3.Session()
        except botocore.exceptions.ProfileNotFound:
            return Response(
                "",
                error=f"AccessDenied (credentials): AWS profile '{profile}' not found - "
                f"run `aws configure sso --profile {profile}`",
            )
        region = m.region or session.region_name or os.environ.get("AWS_REGION", "us-east-1")
        _BEDROCK_CLIENTS[key] = session.client(
            "bedrock-runtime",
            region_name=region,
            config=botocore.config.Config(read_timeout=300, retries={"max_attempts": 2}),
        )
    client = _BEDROCK_CLIENTS[key]
    content = [{"text": user}] + [{"image": {"format": _mime(p), "source": {"bytes": p.read_bytes()}}} for p in images]
    kw = dict(
        modelId=m.model_id,
        messages=[{"role": "user", "content": content}],
        system=[{"text": system}],
        inferenceConfig={"maxTokens": m.max_tokens, "temperature": 0},
    )
    t0 = time.time()
    for attempt in range(retries):
        try:
            r = client.converse(**kw)
            text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
            u = r.get("usage", {})
            return Response(text, u.get("inputTokens", 0), u.get("outputTokens", 0), time.time() - t0)
        except (
            botocore.exceptions.NoCredentialsError,
            botocore.exceptions.TokenRetrievalError,
            botocore.exceptions.SSOTokenLoadError,
            botocore.exceptions.UnauthorizedSSOTokenError,
        ) as e:
            return Response(
                "",
                error=f"AccessDenied (credentials): {type(e).__name__} - add AWS_BEARER_TOKEN_BEDROCK to the "
                "project's .env",
                latency_s=time.time() - t0,
            )
        except botocore.exceptions.ClientError as e:
            code, msg = e.response["Error"]["Code"], e.response["Error"].get("Message", "")
            if (
                code == "ValidationException"
                and "temperature" in msg.lower()
                and "temperature" in kw["inferenceConfig"]
            ):
                kw["inferenceConfig"].pop("temperature")
                continue
            daily_quota = "per day" in msg.lower()  # a daily quota will not clear with seconds of back-off
            retryable = not daily_quota and code in (
                "ThrottlingException",
                "ServiceUnavailableException",
                "ModelNotReadyException",
            )
            transient_access = code == "ResourceNotFoundException" and "use case" in msg.lower()
            if (retryable or transient_access) and attempt < retries - 1:
                time.sleep(6 * (attempt + 1))
                continue
            return Response("", error=f"{code}: {msg[:200]}", latency_s=time.time() - t0)
        except Exception as e:  # network
            if attempt < retries - 1:
                time.sleep(4)
                continue
            return Response("", error=f"{type(e).__name__}: {str(e)[:200]}", latency_s=time.time() - t0)
    return Response("", error="retries exhausted")


# ----------------------------------------------------------------------------- openai-compatible
def ask_openai(m: ModelSpec, images: list[Path], system: str, user: str, retries: int = 5) -> Response:
    parts = [{"type": "text", "text": user}] + [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/{_mime(p)};base64,{base64.b64encode(p.read_bytes()).decode()}"},
        }
        for p in images
    ]
    body = {
        "model": m.model_id,
        "temperature": 0,
        "max_tokens": m.max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": parts}],
    }
    if m.reasoning_tokens is not None:
        body["reasoning"] = {"max_tokens": m.reasoning_tokens}
    headers = {"Content-Type": "application/json"}
    if m.key_env:
        secret = os.environ.get(m.key_env)
        if not secret:
            return Response("", error=f"missing env var {m.key_env}")
        if (m.auth or ("api-key" if m.provider == "azure" else "bearer")) == "api-key":
            headers["api-key"] = secret
        else:
            headers["Authorization"] = f"Bearer {secret}"
    url = (m.base_url or "").rstrip("/") + "/chat/completions"
    if m.api_version:
        url += f"?api-version={m.api_version}"
    t0 = time.time()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), headers)
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read())
            u = data.get("usage", {})
            return Response(
                data["choices"][0]["message"].get("content") or "",
                u.get("prompt_tokens", 0),
                u.get("completion_tokens", 0),
                time.time() - t0,
            )
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")
            # newer reasoning models (e.g. on Azure) reject temperature / max_tokens: adapt once and retry
            if e.code == 400 and "max_tokens" in msg and "max_tokens" in body:
                body["max_completion_tokens"] = body.pop("max_tokens")
                continue
            if e.code == 400 and "temperature" in msg and "temperature" in body:
                body.pop("temperature")
                continue
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                retry_after = e.headers.get("retry-after") if e.headers else None
                try:
                    wait = min(90.0, float(retry_after)) if retry_after else 5 * (attempt + 1)
                except ValueError:
                    wait = 5 * (attempt + 1)
                time.sleep(wait + 1)
                continue
            return Response("", error=f"HTTP {e.code}: {msg[:200]}", latency_s=time.time() - t0)
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(3)
                continue
            return Response("", error=f"{type(e).__name__}: {str(e)[:200]}", latency_s=time.time() - t0)
    return Response("", error="retries exhausted")


# ----------------------------------------------------------------------------- fake (offline)
def ask_fake(m: ModelSpec, images: list[Path], system: str, user: str) -> Response:
    """Answers from extra['answers'] ({task_id: answer}); flips a deterministic share to wrong answers.
    Lets the whole eval -> score pipeline run in tests and dry runs without any API calls."""
    import re
    import zlib

    answers = (m.extra or {}).get("answers", {})
    wrong_rate = (m.extra or {}).get("wrong_rate", 0.0)
    out = []
    for qid in re.findall(r"\[(t\d+)\]", user):
        a = answers.get(qid, "")
        if zlib.crc32(f"{m.name}/{qid}".encode()) % 1000 < wrong_rate * 1000:
            a = "0"
        out.append({"id": qid, "answer": a, "confidence": 0.9})
    tin = 1500 * len(images) + len(user) // 4
    return Response(json.dumps({"answers": out}), tin, 40 * len(out), 0.0)


PROVIDERS = {"bedrock": ask_bedrock, "openai": ask_openai, "azure": ask_openai, "fake": ask_fake}


def ask(m: ModelSpec, images: list[Path], system: str, user: str) -> Response:
    return PROVIDERS[m.provider](m, images, system, user)
