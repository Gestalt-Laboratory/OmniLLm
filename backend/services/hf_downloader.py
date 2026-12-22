"""Resumable, parallel HTTP download of one large file (Hugging Face model weights).

Why not ``hf_hub_download``: since huggingface_hub 2.x every attempt writes to a temporary file with a unique
name and deletes it when it fails, so an interrupted download (OmniLLm restarted, the network dropped for longer
than its retries) starts again from zero, and a killed process leaves the partial file behind for good. A 35 GB
model lost at 70 % costs 25 GB again.

Here the file is fetched in fixed-size chunks with ``Range`` requests, several at a time, into
``<name>.omnillm-part``; ``<name>.omnillm-part.json`` records which chunks are complete. A new run with the same
remote file (same size and etag) skips them. When every chunk is in, the size is checked and, when the etag is a
SHA-256 (Hugging Face's LFS/Xet files), the content too; then the part file becomes the final file atomically.

Each chunk request goes to the Hub URL and follows its redirect to the CDN, so a signed CDN URL that expires during
a long download is never reused; httpx drops ``Authorization`` on the cross-origin redirect, so the token stays
with the Hub.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import httpx

CHUNK_BYTES = 32 * 1024 * 1024
WORKERS = 8
READ_BYTES = 1024 * 1024
#: Attempts per chunk before the download fails (network errors, 5xx, 429), with growing waits.
CHUNK_ATTEMPTS = 6
TIMEOUT = httpx.Timeout(connect=20.0, read=60.0, write=60.0, pool=60.0)
PART_SUFFIX = ".omnillm-part"
STATE_SUFFIX = ".omnillm-part.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DownloadCancelled(Exception):
    pass


class DownloadError(Exception):
    pass


@dataclass
class RemoteFile:
    """One file to fetch: where it goes (relative to the destination folder), how big it is, its etag."""

    path: str
    url: str
    size: int
    etag: str = ""

    @property
    def sha256(self) -> str:
        etag = self.etag.strip('"').lower()
        return etag if _SHA256_RE.match(etag) else ""


def part_paths(dest: Path) -> tuple[Path, Path]:
    return dest.with_name(dest.name + PART_SUFFIX), dest.with_name(dest.name + STATE_SUFFIX)


def _load_state(state_path: Path, remote: RemoteFile, chunk: int) -> set[int]:
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if data.get("size") != remote.size or data.get("etag") != remote.etag or data.get("chunk") != chunk:
        return set()  # another version of the file, or another chunk size: start over
    return {int(i) for i in data.get("done", []) if isinstance(i, int)}


def _save_state(state_path: Path, remote: RemoteFile, chunk: int, done: set[int]) -> None:
    tmp = state_path.with_name(state_path.name + ".tmp")
    tmp.write_text(json.dumps({"size": remote.size, "etag": remote.etag, "chunk": chunk, "done": sorted(done)}),
                   encoding="utf-8")
    os.replace(tmp, state_path)


def download_file(
    remote: RemoteFile,
    dest: Path,
    *,
    headers: Optional[dict[str, str]] = None,
    cancel: Optional[threading.Event] = None,
    on_bytes: Optional[Callable[[int], None]] = None,
    on_phase: Optional[Callable[[str], None]] = None,
    transport: Optional[httpx.BaseTransport] = None,
    workers: int = WORKERS,
    chunk: int = CHUNK_BYTES,
    verify: bool = True,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Fetch ``remote`` into ``dest``, resuming a previous partial run; ``on_bytes(n)`` reports new bytes on disk
    (chunks already done count once, at the start). Raises :class:`DownloadCancelled` or :class:`DownloadError`."""
    cancel = cancel or threading.Event()
    on_bytes = on_bytes or (lambda _n: None)
    on_phase = on_phase or (lambda _p: None)
    headers = dict(headers or {})
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == remote.size:
        on_bytes(remote.size)
        return dest
    part, state_path = part_paths(dest)
    total_chunks = max(1, -(-remote.size // chunk))
    done = _load_state(state_path, remote, chunk) if part.exists() else set()
    if not done and part.exists():
        part.unlink()
    with open(part, "ab"):
        pass
    if part.stat().st_size != remote.size:
        os.truncate(part, remote.size)  # sparse on Linux: no time spent writing zeros
    on_bytes(sum(min(chunk, remote.size - i * chunk) for i in done))

    pending = [i for i in range(total_chunks) if i not in done]
    lock = threading.Lock()
    failure: list[BaseException] = []
    no_ranges = threading.Event()
    last_save = [time.monotonic()]

    def fetch(client: httpx.Client, fh, index: int) -> None:
        start = index * chunk
        end = min(remote.size, start + chunk) - 1
        for attempt in range(CHUNK_ATTEMPTS):
            if cancel.is_set() or failure:
                raise DownloadCancelled()
            written = 0
            try:
                req_headers = {**headers, "Range": f"bytes={start}-{end}"}
                with client.stream("GET", remote.url, headers=req_headers) as resp:
                    if resp.status_code == 200 and remote.size > chunk:
                        no_ranges.set()
                        raise DownloadError("El servidor no admite descargas por rangos.")
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.TransportError(f"HTTP {resp.status_code}")
                    if resp.status_code not in (200, 206):
                        raise DownloadError(f"HTTP {resp.status_code} al descargar {remote.path}")
                    fh.seek(start)
                    for data in resp.iter_bytes(READ_BYTES):
                        if cancel.is_set():
                            raise DownloadCancelled()
                        data = data[: end + 1 - start - written]
                        fh.write(data)
                        written += len(data)
                        on_bytes(len(data))
                        if start + written > end:
                            break
                if start + written != end + 1:
                    raise httpx.TransportError(f"trozo incompleto ({written} de {end + 1 - start} bytes)")
                fh.flush()
                with lock:
                    done.add(index)
                    if time.monotonic() - last_save[0] > 2.0:
                        _save_state(state_path, remote, chunk, done)
                        last_save[0] = time.monotonic()
                return
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                on_bytes(-written)  # the chunk is fetched again whole
                if attempt == CHUNK_ATTEMPTS - 1:
                    raise DownloadError(f"{remote.path}: {exc}") from exc
                sleep(min(30.0, 2.0 ** attempt))

    def worker(queue: list[int]) -> None:
        try:
            with httpx.Client(timeout=TIMEOUT, follow_redirects=True, transport=transport) as client, open(part, "r+b") as fh:
                previous: Optional[tuple[int, int]] = None
                while True:
                    with lock:
                        if not queue or failure:
                            return
                        index = queue.pop(0)
                    fetch(client, fh, index)
                    # Out of the page cache as we go (it would be charged to OmniLLm's unit, see _drop_cache): this
                    # chunk starts being written back now, the previous one is clean by now and goes.
                    current = (index * chunk, min(chunk, remote.size - index * chunk))
                    _drop_cache(fh.fileno(), *current)
                    if previous is not None:
                        _drop_cache(fh.fileno(), *previous)
                    previous = current
        except BaseException as exc:  # noqa: BLE001 - the first error stops every worker
            with lock:
                if not failure:
                    failure.append(exc)

    queue = list(pending)
    threads = [threading.Thread(target=worker, args=(queue,), daemon=True) for _ in range(max(1, min(workers, len(pending))))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with lock:
        _save_state(state_path, remote, chunk, done)
    if failure:
        exc = failure[0]
        if cancel.is_set() or isinstance(exc, DownloadCancelled):
            raise DownloadCancelled()
        if no_ranges.is_set():
            return _single_stream(remote, dest, headers, cancel, on_bytes, transport, verify, on_phase)
        raise exc if isinstance(exc, DownloadError) else DownloadError(str(exc))
    if len(done) != total_chunks:
        raise DownloadError(f"{remote.path}: faltan {total_chunks - len(done)} trozos")
    return _finish(remote, dest, part, state_path, verify, on_phase, cancel)


def _single_stream(remote: RemoteFile, dest: Path, headers: dict[str, str], cancel: threading.Event,
                   on_bytes: Callable[[int], None], transport: Optional[httpx.BaseTransport], verify: bool,
                   on_phase: Callable[[str], None]) -> Path:
    """A server without ranges: one stream from the start (no resume possible)."""
    part, state_path = part_paths(dest)
    state_path.unlink(missing_ok=True)
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, transport=transport) as client, open(part, "wb") as fh:
        with client.stream("GET", remote.url, headers=headers) as resp:
            if resp.status_code != 200:
                raise DownloadError(f"HTTP {resp.status_code} al descargar {remote.path}")
            for data in resp.iter_bytes(READ_BYTES):
                if cancel.is_set():
                    raise DownloadCancelled()
                fh.write(data)
                on_bytes(len(data))
    return _finish(remote, dest, part, state_path, verify, on_phase, cancel)


def _drop_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    """Forget these pages of the file. Cached by this OmniLLm thread, they would stay charged to OmniLLm's own unit
    when the engine (in a scope of its own, ``engine_scope``) maps the model, and ``systemd-oomd`` ranks units by
    that memory: dropped, the engine's first read charges them to the engine."""
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _finish(remote: RemoteFile, dest: Path, part: Path, state_path: Path, verify: bool,
            on_phase: Callable[[str], None], cancel: threading.Event) -> Path:
    size = part.stat().st_size
    if size != remote.size:
        raise DownloadError(f"{remote.path}: tamaño {size}, se esperaban {remote.size} bytes")
    corrupt = False
    with open(part, "rb") as fh:
        if os.name != "nt":  # Windows can't fsync a read-only handle; it has no posix_fadvise either
            on_phase("guardando")
            try:
                os.fsync(fh.fileno())  # on disk before its pages can be dropped, and before it counts as complete
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EBADF):
                    # Not on disk (a full disk, an unplugged USB drive…): kept, so a retry can finish it.
                    raise DownloadError(f"{remote.path}: no se pudo escribir en disco ({exc})") from exc
        if verify and remote.sha256:
            on_phase("verificando")
            digest = hashlib.sha256()
            offset = 0
            while data := fh.read(16 * 1024 * 1024):
                if cancel.is_set():
                    raise DownloadCancelled()
                digest.update(data)
                _drop_cache(fh.fileno(), offset, len(data))
                offset += len(data)
            corrupt = digest.hexdigest() != remote.sha256
        _drop_cache(fh.fileno())
    if corrupt:
        # A corrupt part file can't be fixed chunk by chunk: start over next time.
        part.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        raise DownloadError(f"{remote.path}: el SHA-256 no coincide; se ha descartado la descarga parcial")
    os.replace(part, dest)
    state_path.unlink(missing_ok=True)
    return dest


def discard_partial(dest: Path) -> None:
    part, state_path = part_paths(dest)
    part.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)
