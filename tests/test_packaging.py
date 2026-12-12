import socket
import sys
from pathlib import Path

from backend import config_store
from launch import find_free_port


def test_find_free_port_skips_occupied():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        busy_port = s.getsockname()[1]
        picked = find_free_port("127.0.0.1", busy_port, strict=False, max_tries=20)
        assert picked != busy_port
        assert picked > busy_port


def test_config_store_dev_vs_frozen_paths(monkeypatch, tmp_path: Path):
    # Dev mode
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert config_store.is_frozen() is False
    assert config_store.default_data_dir() == config_store.ROOT_DIR / "data"

    # Frozen mode (Windows path resolution)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "meipass"), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    assert config_store.is_frozen() is True
    assert config_store.bundle_root() == tmp_path / "meipass"
    assert config_store.default_data_dir() == tmp_path / "LocalAppData" / "OmniLLm" / "data"
