import pytest

from subtext.eval import model_config as MC
from subtext.eval.runner import EvalConfig

BASE = """# my comment stays
aws_region: ap-southeast-2
budget: {max_usd: 35, ledger: runs/ledger.jsonl}
cache_dir: runs/cache
models:
  # ---- a group comment
  - {name: a, provider: openai, base_url: "http://x/v1", model_id: m-a, price_in: 1, price_out: 2}
  - {name: b, provider: bedrock, enabled: false, model_id: apac.amazon.nova-lite-v1:0,
     price_in: 0.07, price_out: 0.27}
"""


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(BASE, encoding="utf-8")
    return p


def names(p):
    return {m.name: m for m in EvalConfig.load(p).models}


def test_add_with_preset_keeps_comments(cfg):
    MC.add_model(
        cfg,
        MC.build_entry(
            "sonnet", "anthropic/claude-sonnet-5.5", via="openrouter", price_in=3.0, price_out=15.0, max_tokens=8000
        ),
    )
    m = names(cfg)["sonnet"]
    assert m.provider == "openai" and m.base_url == "https://openrouter.ai/api/v1"
    assert m.key_env == "OPENROUTER_API_KEY" and m.max_tokens == 8000 and m.price_out == 15.0 and m.enabled
    text = cfg.read_text(encoding="utf-8")
    assert "# my comment stays" in text and "# ---- a group comment" in text


def test_azure_preset_uses_deployment_name(cfg):
    MC.add_model(cfg, MC.build_entry("g5", "my-dep", via="azure"))
    m = next(e for e in MC.load_entries(cfg) if e["name"] == "g5")
    assert m["base_url"] == "https://${AZURE_RESOURCE}.openai.azure.com/openai/deployments/my-dep"
    assert m["api_version"] == "2024-10-21"


def test_duplicate_refused_then_replace(cfg):
    with pytest.raises(MC.ModelConfigError):
        MC.add_model(cfg, MC.build_entry("a", "m-new", via="openai"))
    MC.add_model(cfg, MC.build_entry("a", "m-new", via="openai"), replace=True)
    assert names(cfg)["a"].model_id == "m-new"
    assert list(names(cfg)) == ["a", "b"]  # replaced in place


def test_enable_disable_remove_multiline(cfg):
    assert MC.set_enabled(cfg, "b", True) and names(cfg)["b"].enabled
    assert MC.set_enabled(cfg, "a", False) and not names(cfg)["a"].enabled
    assert MC.set_enabled(cfg, "a", False) is False  # already off
    MC.remove_model(cfg, "b")  # entry wrapped over two lines
    assert list(names(cfg)) == ["a"]
    assert "price_in: 0.07" not in cfg.read_text(encoding="utf-8")


def test_bad_input_refused_and_file_untouched(cfg):
    for kw in ({"via": "nope"}, {"provider": "openai"}, {}):
        with pytest.raises(MC.ModelConfigError):
            MC.build_entry("x", "y", **kw)
    with pytest.raises(MC.ModelConfigError):
        MC.build_entry("bad name!", "y", via="openai")
    with pytest.raises(MC.ModelConfigError):
        MC.remove_model(cfg, "missing")
    assert cfg.read_text(encoding="utf-8") == BASE


def test_ids_with_colons_are_quoted(cfg):
    MC.add_model(cfg, MC.build_entry("llava", "llava:13b", via="ollama"))
    assert names(cfg)["llava"].model_id == "llava:13b"
