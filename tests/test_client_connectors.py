import json
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models import LaunchConfig, ServerState
from backend.services.client_connectors import (
    configure_deepseek_harness,
    configure_opencode,
    strip_jsonc_comments,
)


def test_opencode_jsonc_merge_preserves_existing(tmp_path: Path):
    oc_path = tmp_path / "opencode.jsonc"
    oc_path.write_text(
        '{\n  // user comment\n  "$schema": "https://opencode.ai/config.json",\n'
        '  "theme": "dark",\n'
        '  "providers": {\n    "existing": {"name": "Keep Me"}\n  }\n}\n',
        encoding="utf-8",
    )

    res = configure_opencode(
        api_url="http://127.0.0.1:8080",
        model_id="Qwen4-35B-A3B",
        engine="basalt",
        max_context=65536,
        max_output_tokens=8192,
        api_key="sk-test",
        vision="dynamic",
        config_path=oc_path,
    )

    assert res["client"] == "opencode"
    assert (tmp_path / "opencode.jsonc.omnillm.bak").exists()

    written = json.loads(strip_jsonc_comments(oc_path.read_text(encoding="utf-8")))
    assert written["theme"] == "dark"
    assert "existing" in written["providers"]
    assert written["model"] == "omnillm/Qwen4-35B-A3B"
    lf = written["providers"]["omnillm"]
    assert lf["settings"]["baseURL"] == "http://127.0.0.1:8080/v1"
    assert lf["settings"]["apiKey"] == "sk-test"
    model_entry = lf["models"]["Qwen4-35B-A3B"]
    assert model_entry["capabilities"]["input"] == ["text", "image"]
    assert model_entry["limit"]["context"] == 65536
    assert model_entry["limit"]["output"] == 8192
    assert model_entry["limit"]["input"] == 65536 - 8192
    assert written["compaction"]["auto"] is True
    assert written["compaction"]["buffer"] >= 1024


def test_deepseek_harness_yaml_merge_preserves_providers(tmp_path: Path):
    dsh_path = tmp_path / "cordis.patch.yml"
    initial = [
        {
            "id": "agent-default-model",
            "name": "@deepseek-ai/dsh-agent-default-model",
            "config": {"provider": "basalt-local", "model": "Old"},
        },
        {
            "id": "ui-chat",
            "name": "@deepseek-ai/dsh-client-ui-chat",
            "config": {"transcriptView": "detailed"},
        },
        {
            "id": "llm-pi-ai",
            "name": "@deepseek-ai/dsh-llm-pi-ai",
            "config": {
                "providers": {
                    "llama-local": {
                        "displayName": "llama.cpp",
                        "baseURL": "http://127.0.0.1:9999/v1",
                    }
                }
            },
        },
    ]
    dsh_path.write_text(yaml.safe_dump(initial, sort_keys=False), encoding="utf-8")

    res = configure_deepseek_harness(
        api_url="http://127.0.0.1:8080",
        model_id="Qwen4-35B-A3B",
        engine="basalt",
        max_context=65536,
        max_output_tokens=8192,
        api_key="blt-key",
        vision="dynamic",
        config_path=dsh_path,
    )

    assert res["client"] == "deepseek-harness"
    assert (tmp_path / "cordis.patch.yml.omnillm.bak").exists()

    parsed = yaml.safe_load(dsh_path.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in parsed}
    assert by_id["ui-chat"]["config"]["transcriptView"] == "detailed"
    assert by_id["agent-default-model"]["config"] == {
        "provider": "omnillm",
        "model": "Qwen4-35B-A3B",
    }
    providers = by_id["llm-pi-ai"]["config"]["providers"]
    assert "llama-local" in providers
    assert providers["omnillm"]["baseURL"] == "http://127.0.0.1:8080/v1"
    assert providers["omnillm"]["headers"] == {"Authorization": "Bearer blt-key"}
    assert providers["omnillm"]["models"][0]["input"] == ["text", "image"]

    # Calling without an explicit api_key still writes a placeholder Bearer header
    configure_deepseek_harness(
        api_url="http://127.0.0.1:8080",
        model_id="Qwen4-35B-A3B",
        engine="basalt",
        api_key="",
        config_path=dsh_path,
    )
    parsed_no_key = yaml.safe_load(dsh_path.read_text(encoding="utf-8"))
    by_id_no_key = {entry["id"]: entry for entry in parsed_no_key}
    assert by_id_no_key["llm-pi-ai"]["config"]["providers"]["omnillm"]["headers"] == {
        "Authorization": "Bearer omnillm-local"
    }


def test_clients_api_endpoints_with_tmp_overrides(tmp_path: Path, monkeypatch):
    oc_path = tmp_path / "opencode.jsonc"
    dsh_path = tmp_path / "cordis.patch.yml"

    app = create_app(data_dir=tmp_path / "data")
    app.state.client_paths = {
        "opencode": oc_path,
        "deepseek-harness": dsh_path,
    }

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        r_status = client.get("/api/clients/status")
        assert r_status.status_code == 200
        assert r_status.json()["opencode"]["config_path"] == str(oc_path)
        assert r_status.json()["deepseek-harness"]["config_path"] == str(dsh_path)

        # Stopped engine -> 409 Conflict
        r_409 = client.post("/api/clients/configure/opencode")
        assert r_409.status_code == 409

        # Simulate running engine
        running_state = ServerState(
            status="running",
            engine="llamacpp",
            model_name="Demo-Q4_K_M",
            model_path=str(tmp_path / "Demo-Q4_K_M.gguf"),
            api_url="http://127.0.0.1:8088",
            config=LaunchConfig(
                engine="llamacpp",
                model_path=str(tmp_path / "Demo-Q4_K_M.gguf"),
                model_name="Demo-Q4_K_M",
                max_context=32768,
                max_output_tokens=4096,
                port=8088,
            ),
        )
        monkeypatch.setattr(app.state.proc_mgr, "get_state", lambda: running_state)
        monkeypatch.setattr(
            "backend.main.resolve_served_model_id",
            lambda url, fb, key="": "Demo-Q4_K_M",
        )

        r_oc = client.post("/api/clients/configure/opencode")
        assert r_oc.status_code == 200
        assert r_oc.json()["model_id"] == "Demo-Q4_K_M"
        assert oc_path.exists()

        r_dsh = client.post("/api/clients/configure/deepseek-harness")
        assert r_dsh.status_code == 200
        assert r_dsh.json()["model_id"] == "Demo-Q4_K_M"
        assert dsh_path.exists()
