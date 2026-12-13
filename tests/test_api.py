import os
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def _write_gguf(path: Path) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str("llama")),
        ("general.type", 8, pack_str("model")),
        ("tokenizer.ggml.model", 8, pack_str("llama")),
        ("llama.block_count", 4, struct.pack("<I", 8)),
    ]
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 4, len(kvs)))
        for k, vt, raw in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vt))
            f.write(raw)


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


def test_api_compatible_models_and_rescan_invalidation(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models_compat"
    models_dir.mkdir()
    good = models_dir / "GoodLlama-Q4_K_M.gguf"
    bad = models_dir / "BadQwen4-Q4_K_M.gguf"
    aux = models_dir / "mtp-q2_0.gguf"
    _write_gguf(good)
    _write_gguf(bad)
    _write_gguf(aux)

    fake_llama = tmp_path / "llama-server"
    fake_strata = tmp_path / "strata"
    for exe in (fake_llama, fake_strata):
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(exe, 0o755)

    from backend.engines.llamacpp import LlamaCppAdapter
    from backend.engines.strata import StrataAdapter

    probe_calls: list[tuple[str, str]] = []

    def fake_llama_probe(self, model, settings, runtime_dir):
        probe_calls.append(("llamacpp", model.name))
        if model.name == "GoodLlama-Q4_K_M":
            return True, ""
        return False, "unknown pre-tokenizer type: 'qwen4'"

    def fake_strata_probe(self, model, settings, runtime_dir):
        probe_calls.append(("strata", model.name))
        return False, "this is not a model size Strata knows"

    monkeypatch.setattr(LlamaCppAdapter, "probe_model", fake_llama_probe)
    monkeypatch.setattr(StrataAdapter, "probe_model", fake_strata_probe)

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        r_set = client.get("/api/settings")
        assert r_set.status_code == 200
        sett = r_set.json()
        sett["model_folders"] = [{"path": str(models_dir), "label": "Compat", "enabled": True}]
        sett["engine_paths"]["llamacpp"] = str(fake_llama)
        sett["engine_paths"]["strata"] = str(fake_strata)
        assert client.put("/api/settings", json=sett).status_code == 200

        r_llama = client.get("/api/models/compatible", params={"engine": "llamacpp"})
        assert r_llama.status_code == 200
        d_llama = r_llama.json()
        assert d_llama["engine_installed"] is True
        assert [m["name"] for m in d_llama["compatible_models"]] == ["GoodLlama-Q4_K_M"]
        assert [r["model_name"] for r in d_llama["rejected_models"]] == ["BadQwen4-Q4_K_M"]
        assert "unknown pre-tokenizer type" in d_llama["rejected_models"][0]["reason"]
        # Auxiliary mtp-q2_0.gguf was filtered at scan time so it isn't even probed
        assert all("mtp" not in name for _, name in probe_calls)

        r_strata = client.get("/api/models/compatible", params={"engine": "strata"})
        assert r_strata.status_code == 200
        assert r_strata.json()["compatible_models"] == []

        # Cached on repeat call; rescan invalidates cache so probe runs again.
        before = len(probe_calls)
        assert client.get("/api/models/compatible", params={"engine": "llamacpp"}).status_code == 200
        assert len(probe_calls) == before

        assert client.post("/api/models/rescan").status_code == 200
        assert client.get("/api/models/compatible", params={"engine": "llamacpp"}).status_code == 200
        assert len(probe_calls) > before
