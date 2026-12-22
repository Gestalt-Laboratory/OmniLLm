"""The resumable, parallel model downloader (backend.services.hf_downloader) and HFService on top of it."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import httpx
import pytest

from backend.models import DownloadRequest
from backend.services import hf_downloader as dl
from backend.services.hf_service import HFService

BLOB = os.urandom(5 * 1024 * 1024 + 123)  # 5 MiB and a bit: 6 chunks of 1 MiB
SHA = hashlib.sha256(BLOB).hexdigest()
CHUNK = 1024 * 1024
HUB = "https://huggingface.co/org/repo/resolve/abc/model.gguf"
CDN = "https://cdn.example/blob?sig=1"


class Server:
    """The Hub redirects to the CDN, which serves byte ranges; it can fail on chosen chunks or ignore ranges."""

    def __init__(self, blob: bytes = BLOB) -> None:
        self.blob = blob
        self.ranges: list[tuple[int, int]] = []
        self.fail_from: int | None = None  # every range starting at or after this byte fails
        self.flaky: dict[int, int] = {}    # range start -> 503s before it works
        self.ignore_ranges = False
        self.auth_seen: dict[str, str] = {}
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.auth_seen[request.url.host] = request.headers.get("authorization", "")
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": CDN})
        rng = request.headers.get("range")
        if self.ignore_ranges or not rng:
            return httpx.Response(200, content=self.blob)
        start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
        with self.lock:
            if self.flaky.get(start, 0) > 0:
                self.flaky[start] -= 1
                return httpx.Response(503)
            self.ranges.append((start, end))
        if self.fail_from is not None and start >= self.fail_from:
            raise httpx.ConnectError("caída", request=request)
        return httpx.Response(206, content=self.blob[start:end + 1])


def remote(size: int = len(BLOB), etag: str = SHA) -> dl.RemoteFile:
    return dl.RemoteFile(path="model.gguf", url=HUB, size=size, etag=etag)


def fetch(server: Server, dest: Path, **kw):
    seen = []
    out = dl.download_file(remote(**kw.pop("remote", {})), dest, headers={"Authorization": "Bearer hf_x"},
                           transport=httpx.MockTransport(server), chunk=CHUNK, workers=3, sleep=lambda _s: None,
                           on_bytes=seen.append, **kw)
    return out, seen


def test_parallel_download_is_verified_and_moved_in_place(tmp_path: Path) -> None:
    server = Server()
    dest = tmp_path / "model.gguf"
    out, seen = fetch(server, dest)
    assert out == dest and dest.read_bytes() == BLOB and sum(seen) == len(BLOB)
    assert sorted(server.ranges)[0] == (0, CHUNK - 1) and len(server.ranges) == 6
    part, state = dl.part_paths(dest)
    assert not part.exists() and not state.exists()
    # The token goes to the Hub, never to the CDN it redirects to.
    assert server.auth_seen["huggingface.co"] == "Bearer hf_x" and server.auth_seen["cdn.example"] == ""


def test_an_interrupted_download_resumes_where_it_stopped(tmp_path: Path) -> None:
    server = Server()
    server.fail_from = 3 * CHUNK
    dest = tmp_path / "model.gguf"
    with pytest.raises(dl.DownloadError):
        fetch(server, dest)
    part, state = dl.part_paths(dest)
    assert part.exists() and json.loads(state.read_text())["done"] == [0, 1, 2]
    server.fail_from, server.ranges = None, []
    out, seen = fetch(server, dest)
    assert out.read_bytes() == BLOB
    assert sorted(s for s, _ in server.ranges) == [3 * CHUNK, 4 * CHUNK, 5 * CHUNK]  # only what was missing
    assert seen[0] == 3 * CHUNK  # progress starts from what was on disk


def test_another_version_of_the_file_starts_over(tmp_path: Path) -> None:
    server = Server()
    server.fail_from = 2 * CHUNK
    dest = tmp_path / "model.gguf"
    with pytest.raises(dl.DownloadError):
        fetch(server, dest)
    new = os.urandom(len(BLOB))
    server2 = Server(new)
    out, _ = fetch(server2, dest, remote={"etag": hashlib.sha256(new).hexdigest()})
    assert out.read_bytes() == new and len(server2.ranges) == 6


def test_transient_errors_are_retried(tmp_path: Path) -> None:
    server = Server()
    server.flaky = {CHUNK: 2, 4 * CHUNK: 1}
    out, _ = fetch(server, tmp_path / "model.gguf")
    assert out.read_bytes() == BLOB


def test_a_corrupt_download_is_discarded(tmp_path: Path) -> None:
    dest = tmp_path / "model.gguf"
    with pytest.raises(dl.DownloadError, match="SHA-256"):
        fetch(Server(), dest, remote={"etag": "0" * 64})
    assert not dest.exists() and not dl.part_paths(dest)[0].exists()


def test_a_server_without_ranges_still_works(tmp_path: Path) -> None:
    server = Server()
    server.ignore_ranges = True
    out, _ = fetch(server, tmp_path / "model.gguf")
    assert out.read_bytes() == BLOB


def test_cancel_stops_at_once(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(dl.DownloadCancelled):
        fetch(Server(), tmp_path / "model.gguf", cancel=cancel)


def test_an_existing_complete_file_is_not_downloaded_again(tmp_path: Path) -> None:
    server = Server()
    dest = tmp_path / "model.gguf"
    dest.write_bytes(BLOB)
    fetch(server, dest)
    assert server.ranges == []


# ── HFService ─────────────────────────────────────────────────────────────
FAST = {"chunk": CHUNK, "workers": 3, "sleep": lambda _s: None}


def wait_for(svc: HFService, task_id: str, statuses: set[str], timeout: float = 10.0):
    end = time.time() + timeout
    while time.time() < end:
        task = next(t for t in svc.list_downloads() if t.id == task_id)
        if task.status in statuses:
            return task
        time.sleep(0.05)
    raise AssertionError(f"la descarga no llegó a {statuses}: {task}")


def service(tmp_path: Path, server: Server, path: str = "model.gguf", done: list | None = None) -> HFService:
    resolver = lambda repo, files, token: [dl.RemoteFile(path=path, url=HUB, size=len(BLOB), etag=SHA)]  # noqa: E731
    return HFService(on_download_complete=(done.append if done is not None else None), state_path=tmp_path / "downloads.json",
                     resolver=resolver, transport=httpx.MockTransport(server), download_options=FAST)


def request(tmp_path: Path) -> DownloadRequest:
    return DownloadRequest(repo_id="org/repo", files=["model.gguf"], target_dir=str(tmp_path / "models"), total_bytes=1)


def test_service_downloads_and_remembers(tmp_path: Path) -> None:
    done: list = []
    svc = service(tmp_path, Server(), done=done)
    task = svc.start_download(request(tmp_path))
    final = wait_for(svc, task.id, {"completed", "failed"})
    assert final.status == "completed", final.error
    assert final.total_bytes == len(BLOB) and final.percent == 100.0  # the real size, not the request's guess
    assert (tmp_path / "models" / "model.gguf").read_bytes() == BLOB and done == [str(tmp_path / "models")]
    saved = json.loads((tmp_path / "downloads.json").read_text())
    assert saved[0]["status"] == "completed" and "token" not in json.dumps(saved)


def test_a_restart_resumes_and_a_failure_can_be_retried(tmp_path: Path) -> None:
    server = Server()
    server.fail_from = 2 * CHUNK
    svc = service(tmp_path, server)
    task = svc.start_download(request(tmp_path))
    failed = wait_for(svc, task.id, {"failed"})
    assert "Reintentar" in failed.error
    # As if OmniLLm had been killed mid-download: the saved task says "downloading".
    state = json.loads((tmp_path / "downloads.json").read_text())
    state[0]["status"] = "downloading"
    (tmp_path / "downloads.json").write_text(json.dumps(state))
    server.fail_from, server.ranges = None, []
    svc2 = service(tmp_path, server)
    assert svc2.list_downloads()[0].phase == "reanudando"
    assert svc2.resume_interrupted() == 1
    assert wait_for(svc2, task.id, {"completed", "failed"}).status == "completed"
    assert len(server.ranges) == 4  # chunks 2..5 only
    # Retry on a failed one.
    server3 = Server()
    server3.fail_from = 0
    svc3 = service(tmp_path / "otra", server3)
    t3 = svc3.start_download(request(tmp_path / "otra"))
    wait_for(svc3, t3.id, {"failed"})
    server3.fail_from = None
    assert svc3.retry_download(t3.id)
    assert wait_for(svc3, t3.id, {"completed", "failed"}).status == "completed"


def test_cancel_discards_the_partial_file(tmp_path: Path) -> None:
    server = Server()
    gate = threading.Event()
    original = server.__call__

    def slow(request: httpx.Request) -> httpx.Response:
        gate.wait(5)
        return original(request)

    resolver = lambda repo, files, token: [dl.RemoteFile(path="model.gguf", url=HUB, size=len(BLOB), etag=SHA)]  # noqa: E731
    svc = HFService(state_path=tmp_path / "d.json", resolver=resolver, transport=httpx.MockTransport(slow),
                    download_options=FAST)
    task = svc.start_download(request(tmp_path))
    time.sleep(0.2)
    assert svc.cancel_download(task.id)
    gate.set()
    assert wait_for(svc, task.id, {"cancelled", "completed", "failed"}).status == "cancelled"
    assert not dl.part_paths(tmp_path / "models" / "model.gguf")[0].exists()


def test_a_path_outside_the_folder_is_refused(tmp_path: Path) -> None:
    svc = service(tmp_path, Server(), path="../fuera.gguf")
    task = svc.start_download(request(tmp_path))
    assert "fuera de la carpeta" in wait_for(svc, task.id, {"failed", "completed"}).error
    assert not (tmp_path / "fuera.gguf").exists()


def test_a_download_leaves_no_page_cache_charged_to_omnillm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine, in a scope of its own, must be the one its model's pages are charged to (engine_scope)."""
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise no existe aquí")
    calls: list[tuple[int, int, int]] = []
    real = os.posix_fadvise

    def spy(fd, off, length, advice):
        calls.append((off, length, advice))
        return real(fd, off, length, advice)

    monkeypatch.setattr(os, "posix_fadvise", spy)
    phases: list[str] = []
    fetch(Server(), tmp_path / "model.gguf", on_phase=phases.append)
    dropped = {(off, length) for off, length, advice in calls if advice == os.POSIX_FADV_DONTNEED}
    chunks = {(i * CHUNK, min(CHUNK, len(BLOB) - i * CHUNK)) for i in range(6)}
    assert chunks <= dropped  # each chunk while downloading
    assert (0, 0) in dropped  # and the whole file at the end
    assert phases[:2] == ["guardando", "verificando"]


def test_a_file_that_did_not_reach_the_disk_is_kept_for_a_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name == "nt":
        pytest.skip("en Windows no se hace fsync")
    import errno

    def no_space(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", no_space)
    dest = tmp_path / "model.gguf"
    with pytest.raises(dl.DownloadError, match="no se pudo escribir en disco"):
        fetch(Server(), dest)
    assert not dest.exists() and dl.part_paths(dest)[0].exists()  # kept: «Reintentar» finishes it
