from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.main as backend_main

LOCAL = "http://127.0.0.1:7860"


@pytest.fixture
def spa(monkeypatch, tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>index</html>", encoding="utf-8")
    (dist / "logo.png").write_bytes(b"png")
    secret = tmp_path / "secret.txt"
    secret.write_text("OUTSIDE-DIST", encoding="utf-8")
    monkeypatch.setattr(backend_main, "FRONTEND_DIST", dist)
    app = backend_main.create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url=LOCAL) as client:
        yield client, secret


def test_spa_serves_its_own_files(spa):
    client, _ = spa
    assert client.get("/logo.png").content == b"png"
    assert "index" in client.get("/models").text


@pytest.mark.parametrize("kind", ["dotdot", "dotdot_slash", "absolute", "absolute_encoded"])
def test_spa_never_serves_files_outside_dist(spa, kind: str):
    client, secret = spa
    path = {
        "dotdot": "/%2e%2e/secret.txt",
        "dotdot_slash": "/..%2fsecret.txt",
        "absolute": "//" + secret.as_posix().lstrip("/"),
        "absolute_encoded": "/" + secret.as_posix().replace("/", "%2f"),
    }[kind]
    r = client.get(LOCAL + path)
    assert "OUTSIDE-DIST" not in r.text
