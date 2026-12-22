"""Official builds Strata only takes with --family/--model (Qwen4-35B-A3B) are listed and launched with the hint
`strata scan` gives; custom builds Strata reads by path are left alone."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.engines import get_adapter
from backend.engines import strata as strata_module
from backend.engines.strata import scan_family_hint
from backend.models import AppSettings, LaunchConfig, LocalModel

REFUSED = "strata: These files cannot be used as they are (this is not a model size Strata knows).\n"


def _build(family: str, model: str, shard1: Path, state: str = "complete", can_start: bool = True) -> dict:
    return {"family": family, "model": model, "state": state, "can_start": can_start,
            "files": [{"role": "shard1", "path": str(shard1)}]}


def _scan(*builds: dict) -> str:
    return json.dumps({"schema_version": 1, "ok": True, "builds": list(builds)})


def _settings() -> AppSettings:
    return AppSettings(engine_paths={"strata": "strata"})


@pytest.fixture
def files(tmp_path: Path) -> SimpleNamespace:
    qwen4 = tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    custom = tmp_path / "Qwen3.8-Uncensored" / "Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-00001-of-00002.gguf"
    other = tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL" / "mmproj-BF16.gguf"
    for p in (qwen4, custom, other):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"GGUF")
    return SimpleNamespace(qwen4=str(qwen4), custom=str(custom), other=str(other), rt=tmp_path / "rt")


@pytest.fixture(autouse=True)
def _fresh_memo():
    strata_module._HINT_MEMO.clear()
    yield
    strata_module._HINT_MEMO.clear()


class FakeStrata:
    """`strata scan` answers ``scans[path]``; `launch --plan` accepts a path in ``by_path`` or any hinted call."""

    def __init__(self, scans: dict[str, str], by_path: set[str]) -> None:
        self.scans, self.by_path, self.calls = scans, by_path, []

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        if "scan" in argv:
            out = self.scans.get(argv[argv.index("scan") + 1], "")
            return SimpleNamespace(returncode=0 if out else 2, stdout=out, stderr="")
        if "--plan" in argv:
            path = argv[argv.index("--model-path") + 1]
            ok = path in self.by_path or "--family" in argv
            return SimpleNamespace(returncode=0 if ok else 5, stdout=b"", stderr=b"" if ok else REFUSED.encode())
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def count(self, word: str) -> int:
        return sum(1 for c in self.calls if word in c)


@pytest.fixture
def fake(monkeypatch):
    def install(scans: dict[str, str], by_path: set[str]) -> FakeStrata:
        f = FakeStrata(scans, by_path)
        monkeypatch.setattr(strata_module.subprocess, "run", f)
        return f

    return install


# ── scan_family_hint ──────────────────────────────────────────────────────
def test_scan_family_hint_cases(fake, files) -> None:
    q = files.qwen4
    cases = [
        (_scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(q))), ["--family", "qwen4-35b-a3b", "--model", "UD-Q4_K_XL"]),
        (_scan(_build("", "Qwen3.8-Uncensored", Path(q))), []),  # custom build: Strata reads it by path
        (_scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(q), "partial", False)), []),
        (_scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(q)), _build("qwen4-35b-a3b", "UD-IQ4_XS", Path(q))), []),
        (_scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(files.other))), []),  # the build is another file's
        (_scan(), []),
        ("not json", []),
        ("", []),  # scan failed
    ]
    for scan, expected in cases:
        fake({q: scan} if scan else {}, set())
        assert scan_family_hint(_settings(), q) == expected, scan


# ── probe ─────────────────────────────────────────────────────────────────
def _model(path: str) -> LocalModel:
    return LocalModel(id="m", name=Path(path).stem, path=path, folder="t", size_bytes=1, format="gguf",
                      compatible_engines=["strata"])


def test_a_build_refused_by_path_is_compatible_with_the_scan_hint(fake, files) -> None:
    f = fake({files.qwen4: _scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(files.qwen4)))}, set())
    assert get_adapter("strata").probe_model(_model(files.qwen4), _settings(), files.rt) == (True, "")
    hinted = [c for c in f.calls if "--plan" in c and "--family" in c]
    assert hinted and hinted[0][-1] == "--plan" and "UD-Q4_K_XL" in hinted[0]


def test_a_custom_build_taken_by_path_is_not_scanned(fake, files) -> None:
    f = fake({files.custom: _scan(_build("", "Qwen3.8", Path(files.custom)))}, {files.custom})
    assert get_adapter("strata").probe_model(_model(files.custom), _settings(), files.rt) == (True, "")
    assert f.count("scan") == 0


def test_a_refused_build_without_a_hint_stays_incompatible(fake, files) -> None:
    fake({files.custom: _scan(_build("", "Qwen3.8", Path(files.custom)))}, set())
    ok, reason = get_adapter("strata").probe_model(_model(files.custom), _settings(), files.rt)
    assert not ok and "not a model size Strata knows" in reason


# ── launch ────────────────────────────────────────────────────────────────
def _spec(path: str, rt: Path, **cfg):
    config = LaunchConfig(engine="strata", model_path=path, **cfg)
    return get_adapter("strata").build_launch_spec(config, _settings(), rt)


def test_the_launch_carries_the_hint_the_probe_used(fake, files) -> None:
    fake({files.qwen4: _scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(files.qwen4)))}, set())
    argv = _spec(files.qwen4, files.rt).argv
    i = argv.index("--model-path")
    assert argv[i : i + 6] == ["--model-path", files.qwen4, "--family", "qwen4-35b-a3b", "--model", "UD-Q4_K_XL"]
    assert "--plan" not in argv


def test_the_hint_is_worked_out_once_per_file(fake, files) -> None:
    f = fake({files.qwen4: _scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(files.qwen4)))}, set())
    get_adapter("strata").probe_model(_model(files.qwen4), _settings(), files.rt)
    calls = len(f.calls)
    for _ in range(3):  # the Launcher's preview, on every form change
        assert "--family" in _spec(files.qwen4, files.rt).argv
    assert len(f.calls) == calls


def test_a_launch_strata_takes_by_path_gets_no_hint(fake, files) -> None:
    f = fake({files.custom: _scan(_build("", "Qwen3.8", Path(files.custom)))}, {files.custom})
    assert "--family" not in _spec(files.custom, files.rt).argv
    assert f.count("scan") == 0


@pytest.mark.parametrize("extra", ["--family other --model X", "--family=other", "--model=X", "--model-path /x.gguf"])
def test_the_users_own_model_flags_win(fake, files, extra: str) -> None:
    f = fake({files.qwen4: _scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(files.qwen4)))}, set())
    argv = _spec(files.qwen4, files.rt, extra_args=extra).argv
    assert "qwen4-35b-a3b" not in argv
    assert f.count("--plan") == 0


def test_a_path_not_on_this_computer_asks_strata_nothing(fake, files) -> None:
    f = fake({}, set())
    assert "--family" not in _spec("/no/such/model.gguf", files.rt).argv
    assert f.calls == []


def test_vision_with_the_hint_warns_about_the_picture_reader_download(fake, files) -> None:
    fake({files.qwen4: _scan(_build("qwen4-35b-a3b", "UD-Q4_K_XL", Path(files.qwen4)))}, set())
    assert any("0,9 GB" in w for w in _spec(files.qwen4, files.rt, vision="on").warnings)
    assert not any("0,9 GB" in w for w in _spec(files.qwen4, files.rt, vision="off").warnings)
