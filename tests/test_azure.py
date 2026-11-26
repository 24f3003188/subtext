"""Azure AI Foundry protocol, tested against a local fake endpoint (no network, no key)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from subtext.eval.providers import ModelSpec, ask

SEEN = []


class FakeAzure(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "headers": dict(self.headers), "body": body})
        if self.headers.get("api-key") != "test-key" or "api-version=2025-01-01" not in self.path:
            self.send_response(401)
            self.end_headers()
            return
        if "max_tokens" in body:  # behave like newer reasoning deployments
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Unsupported parameter: max_tokens; use max_completion_tokens"}}')
            return
        out = {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 1234, "completion_tokens": 5}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeAzure)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/openai/deployments/gpt-test"
    srv.shutdown()


def test_azure_api_key_header_version_and_param_adaptation(server, tmp_path, monkeypatch):
    monkeypatch.setenv("AZURE_TEST_KEY", "test-key")
    img = tmp_path / "p.png"
    Image.new("RGB", (8, 8), "white").save(img)
    m = ModelSpec(
        name="az",
        provider="azure",
        model_id="gpt-test",
        base_url=server,
        key_env="AZURE_TEST_KEY",
        api_version="2025-01-01",
        max_tokens=50,
    )
    SEEN.clear()
    r = ask(m, [img], "sys", "user")
    assert r.error is None and r.text == "OK" and r.input_tokens == 1234
    hdrs = {k.lower(): v for k, v in SEEN[-1]["headers"].items()}  # HTTP headers are case-insensitive
    assert "authorization" not in hdrs and hdrs["api-key"] == "test-key"
    assert "max_completion_tokens" in SEEN[-1]["body"] and "max_tokens" not in SEEN[-1]["body"]
    assert SEEN[-1]["body"]["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_azure_missing_key_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("AZURE_NOPE", raising=False)
    m = ModelSpec(name="az", provider="azure", model_id="x", base_url="http://127.0.0.1:9", key_env="AZURE_NOPE")
    assert "missing env var AZURE_NOPE" in ask(m, [], "s", "u").error
