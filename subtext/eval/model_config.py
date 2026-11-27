"""Manage the model list (configs/models.yaml) from the command line: list, add, remove, enable, disable.

Edits are surgical: each model is one flow-style entry (`- {name: ..., ...}`, possibly wrapped over lines), so we
change only that entry and keep every comment and the file's layout. After each edit the file is re-loaded with
the same loader the runner uses; if it no longer parses, the original is restored and the edit is refused.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

# Known services: what a short `--via` name expands to. All except azure/bedrock speak the OpenAI chat API.
PRESETS: dict[str, dict] = {
    "openai": {"provider": "openai", "base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "openrouter": {"provider": "openai", "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "aicredits": {"provider": "openai", "base_url": "https://api.aicredits.in/v1", "key_env": "AICREDITS_API_KEY"},
    "gemini": {
        "provider": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
    },
    "xai": {"provider": "openai", "base_url": "https://api.x.ai/v1", "key_env": "XAI_API_KEY"},
    "ollama": {"provider": "openai", "base_url": "http://localhost:11434/v1"},
    "azure": {
        "provider": "azure",
        "base_url": "https://${AZURE_RESOURCE}.openai.azure.com/openai/deployments/{model_id}",
        "key_env": "AZURE_API_KEY",
        "api_version": "2024-10-21",
    },
    "bedrock": {"provider": "bedrock"},
}
PRESET_NOTES = {
    "openai": "OpenAI API",
    "openrouter": "one key for many vendors (Claude, Gemini, Grok, Llama, ...)",
    "aicredits": "Indian gateway, pays in INR/UPI; keep concurrency <= 3",
    "gemini": "Google AI Studio key (OpenAI-compatible endpoint)",
    "xai": "xAI Grok API",
    "ollama": "a model running on this computer (no key)",
    "azure": "Azure AI Foundry deployment; MODEL_ID is the deployment name; needs AZURE_RESOURCE in .env",
    "bedrock": "AWS Bedrock model or inference-profile id; credentials from .env / AWS profile",
}
FIELD_ORDER = [
    "name",
    "provider",
    "enabled",
    "key_env",
    "base_url",
    "api_version",
    "region",
    "model_id",
    "max_tokens",
    "price_in",
    "price_out",
    "tpm",
    "concurrency",
]
_NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ModelConfigError(ValueError):
    pass


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return f"{v:g}" if isinstance(v, float) else str(v)
    s = str(v)
    plain = re.fullmatch(r"[A-Za-z0-9._/-]+", s)
    try:  # quote anything YAML would read back as something else (dates, numbers, booleans, null)
        same = yaml.safe_load(s) == s
    except yaml.YAMLError:
        same = False
    return s if plain and same else json.dumps(s)


def build_entry(name: str, model_id: str, via: str | None = None, **fields) -> dict:
    """Expand a preset and explicit fields into one model entry (explicit fields win)."""
    if not _NAME_OK.match(name):
        raise ModelConfigError(f"model name {name!r}: use letters, digits, '.', '_' or '-'")
    entry: dict = {}
    if via:
        if via not in PRESETS:
            raise ModelConfigError(f"unknown service {via!r}; choose from: {', '.join(PRESETS)}")
        entry.update(PRESETS[via])
        if "base_url" in entry:
            entry["base_url"] = entry["base_url"].replace("{model_id}", model_id)
    entry.update({k: v for k, v in fields.items() if v is not None})
    entry["name"], entry["model_id"] = name, model_id
    if "provider" not in entry:
        raise ModelConfigError("give --via SERVICE or --provider (openai | azure | bedrock)")
    if entry["provider"] not in ("openai", "azure", "bedrock", "fake"):
        raise ModelConfigError(f"unknown provider {entry['provider']!r}")
    if entry["provider"] in ("openai", "azure") and not entry.get("base_url"):
        raise ModelConfigError("this provider needs --base-url (or a --via service that sets it)")
    if entry.get("enabled") is True:
        entry.pop("enabled")  # enabled is the default; only write it when false
    return entry


def format_entry(entry: dict) -> str:
    keys = [k for k in FIELD_ORDER if k in entry] + sorted(k for k in entry if k not in FIELD_ORDER)
    body = ", ".join(f"{k}: {_fmt(entry[k])}" for k in keys)
    return f"  - {{{body}}}"


def _spans(lines: list[str]) -> dict[str, tuple[int, int]]:
    """name -> (first line, last line) of each flow-style model entry."""
    out = {}
    i = 0
    while i < len(lines):
        m = re.match(r"^\s*-\s*\{\s*name:\s*\"?([^,\"}]+?)\"?\s*,", lines[i])
        if m:
            depth, j = 0, i
            while j < len(lines):
                depth += lines[j].count("{") - lines[j].count("}")
                if depth <= 0:
                    break
                j += 1
            out[m.group(1).strip()] = (i, j)
            i = j + 1
        else:
            i += 1
    return out


def load_entries(path: Path) -> list[dict]:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return list(d.get("models") or [])


def _write_checked(path: Path, new_text: str) -> None:
    from subtext.eval.runner import EvalConfig

    path = Path(path)
    old = path.read_text(encoding="utf-8")
    path.write_text(new_text, encoding="utf-8")
    try:
        EvalConfig.load(path)
    except Exception as e:  # noqa: BLE001 - any parse/validation failure means the edit is refused
        path.write_text(old, encoding="utf-8")
        raise ModelConfigError(f"edit refused, config would not load: {e}") from e


def add_model(path: Path, entry: dict, replace: bool = False) -> None:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    spans = _spans(lines)
    line = format_entry(entry)
    if entry["name"] in spans:
        if not replace:
            raise ModelConfigError(f"a model named {entry['name']!r} already exists (use --replace to overwrite)")
        a, b = spans[entry["name"]]
        lines[a : b + 1] = [line]
        new = "\n".join(lines) + "\n"
    else:
        marker = "  # ---- added with `subtext models add`"
        tail = "" if marker in text else "\n" + marker + "\n"
        new = text.rstrip("\n") + "\n" + tail + line + "\n"
    _write_checked(path, new)


def remove_model(path: Path, name: str) -> None:
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    spans = _spans(lines)
    if name not in spans:
        raise ModelConfigError(f"no model named {name!r}")
    a, b = spans[name]
    del lines[a : b + 1]
    _write_checked(path, "\n".join(lines) + "\n")


def set_enabled(path: Path, name: str, on: bool) -> bool:
    """Returns True if the file changed."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    spans = _spans(lines)
    if name not in spans:
        raise ModelConfigError(f"no model named {name!r}")
    a, b = spans[name]
    block = "\n".join(lines[a : b + 1])
    if re.search(r"\benabled:\s*(true|false)\b", block):
        new_block = re.sub(r"\benabled:\s*(true|false)\b", f"enabled: {'true' if on else 'false'}", block, count=1)
    elif on:
        return False  # absent means enabled
    else:
        new_block = re.sub(r"(provider:\s*[^,}]+)", r"\1, enabled: false", block, count=1)
    if new_block == block:
        return False
    lines[a : b + 1] = new_block.split("\n")
    _write_checked(path, "\n".join(lines) + "\n")
    return True
