from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def test_api_endpoints_end_to_end(tmp_path: Path):
    models_dir = tmp_path / "models_custom"
    models_dir.mkdir()
    (models_dir / "Demo-Q4_K_M.gguf").write_bytes(b"gguf-bytes")

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        r_sys = client.get("/api/system/info")
        assert r_sys.status_code == 200
        assert r_sys.json()["ram_total_bytes"] > 0

        r_eng = client.get("/api/engines")
        assert r_eng.status_code == 200
        ids = {e["id"] for e in r_eng.json()}
        assert ids == {"basalt", "strata", "llamacpp", "vllm", "ollama"}

        r_add = client.post("/api/folders", json={"path": str(models_dir), "label": "Custom"})
        assert r_add.status_code == 200

        r_mods = client.get("/api/models/local")
        assert r_mods.status_code == 200
        names = [m["name"] for m in r_mods.json()]
        assert "Demo-Q4_K_M" in names

        r_prev = client.post(
            "/api/engines/preview",
            json={
                "engine": "llamacpp",
                "model_path": str(models_dir / "Demo-Q4_K_M.gguf"),
                "max_context": 32768,
                "max_output_tokens": 2048,
                "kv_cache_type": "q8_0",
                "port": 8089,
            },
        )
        assert r_prev.status_code == 200
        assert "--cache-type-k q8_0" in r_prev.json()["command"]

        r_pre_save = client.post(
            "/api/presets",
            json={
                "name": "DemoPreset",
                "config": {
                    "engine": "llamacpp",
                    "model_path": str(models_dir / "Demo-Q4_K_M.gguf"),
                    "max_context": 32768,
                },
            },
        )
        assert r_pre_save.status_code == 200
        pid = r_pre_save.json()["id"]

        r_pres = client.get("/api/presets")
        assert any(p["id"] == pid for p in r_pres.json())

        r_del = client.delete(f"/api/presets/{pid}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True


def test_fs_browse_and_exact_repo_search(tmp_path: Path, monkeypatch):
    sub = tmp_path / "subdir"
    sub.mkdir()
    (tmp_path / "model.gguf").write_bytes(b"gguf")
    (tmp_path / "pack.basalt").write_bytes(b"basalt")
    (tmp_path / "readme.txt").write_text("ignore", encoding="utf-8")

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        # Root drives view
        r_root = client.get("/api/fs/browse", params={"path": "", "mode": "folder"})
        assert r_root.status_code == 200
        assert len(r_root.json()["drives"]) >= 1

        # File mode with extension filter
        r_files = client.get(
            "/api/fs/browse",
            params={"path": str(tmp_path), "mode": "file", "extensions": ".gguf,.basalt"},
        )
        assert r_files.status_code == 200
        names = [e["name"] for e in r_files.json()["entries"]]
        assert "subdir" in names
        assert "model.gguf" in names
        assert "pack.basalt" in names
        assert "readme.txt" not in names

        # Folder mode omits files
        r_folders = client.get(
            "/api/fs/browse",
            params={"path": str(tmp_path), "mode": "folder"},
        )
        assert r_folders.status_code == 200
        f_names = [e["name"] for e in r_folders.json()["entries"]]
        assert "subdir" in f_names
        assert "model.gguf" not in f_names

        # Exact owner/repo lookup in HFService
        class FakeInfo:
            id = "custom/MyModel-GGUF"
            downloads = 42
            likes = 7
            tags = ["gguf"]
            pipeline_tag = "text-generation"
            last_modified = "2026-12-01"

        class FakeApi:
            def model_info(self, repo_id):
                assert repo_id == "custom/MyModel-GGUF"
                return FakeInfo()

            def list_models(self, **kwargs):
                return []

        monkeypatch.setattr(app.state.hf_svc, "_api", lambda token="": FakeApi())
        r_hf = client.get(
            "/api/hf/search",
            params={"q": "custom/MyModel-GGUF", "engine": "all", "variant": "all"},
        )
        assert r_hf.status_code == 200
        assert r_hf.json()[0]["repo_id"] == "custom/MyModel-GGUF"
