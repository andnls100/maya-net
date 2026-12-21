#!/usr/bin/env python3
"""Maya remote model loader: Hugging Face -> memfd -> symlink -> Maya.

This launcher keeps model weights in RAM only (memfd), links them into
/dev/shm/maya-remote/<profile>/ and hands that directory to Maya's setup.
Nothing is ever written to ordinary disk.

Stages: T2 profile/metadata/resolve, T3 memfd chunked download,
T4 memory budget gate, T5 in-memory dir + symlinks, T6/T7 launcher flow.
"""

import concurrent.futures
import ctypes
import ctypes.util
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlsplit

HERE = Path(__file__).resolve().parent
# MAYA_REMOTE_CONFIG / MAYA_REMOTE_HF_BASE exist for hermetic tests only;
# production behaviour is unchanged when they are unset.
CONFIG_PATH = (Path(os.environ["MAYA_REMOTE_CONFIG"])
               if os.environ.get("MAYA_REMOTE_CONFIG")
               else HERE / "maya_remote_models.json")

HF_BASE = os.environ.get("MAYA_REMOTE_HF_BASE", "") or "https://huggingface.co"
USER_AGENT = "maya-remote/0.1"
MAX_REDIRECTS = 5
HTTP_TIMEOUT = 30

MAX_RETRIES = 5
REPORT_EVERY = 5.0
READ_BLOCK = 1 * 1024 * 1024
HASH_BLOCK = 8 * 1024 * 1024
RETRY_BACKOFF = 0.5
RETRY_CAP = 60.0
_MEMFD_FLAGS = getattr(os, "MFD_CLOEXEC", 0x0001) | getattr(os, "MFD_ALLOW_SEALING", 0x0002)
_SYS_MEMFD = {"x86_64": 319, "aarch64": 385, "i686": 356, "armv7l": 385,
              "ppc64le": 360, "s390x": 350}


def _memfd_create(name):
    """memfd_create via os.memfd_create, or the raw syscall when the running
    Python was built against kernel headers too old to expose it (the syscall
    itself is present on this host).  RAM-only either way."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, _MEMFD_FLAGS)
    import platform
    number = _SYS_MEMFD.get(platform.machine())
    if number is None:
        raise RemoteError("memfd_create unavailable: unknown machine and "
                          "os.memfd_create missing")
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6",
                       use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.syscall.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_uint]
    ctypes.set_errno(0)
    fd = libc.syscall(number, name.encode("utf-8"), _MEMFD_FLAGS)
    if fd < 0:
        err = ctypes.get_errno()
        raise RemoteError(f"memfd_create syscall failed: errno {err} "
                          f"({os.strerror(err) if err else 'unknown'})")
    return fd

_DEFAULT_PORTS = {"http": 80, "https": 443}


class RemoteError(RuntimeError):
    """Fatal launcher error (config, network, memory, ...)."""


class ConfigError(RemoteError):
    pass


class _FatalHTTP(RemoteError):
    """HTTP condition that must not be retried (200/404/416, ...)."""


# --------------------------------------------------------------------------- #
# Configuration (maya_remote_models.json)
# --------------------------------------------------------------------------- #

_REQUIRED_MODEL_KEYS = {"setup_model", "dir_flag", "config", "setup_args", "files"}
_REQUIRED_FILE_KEYS = {"repo", "revision", "path", "size", "sha256"}


def _pairs_no_dupes(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ConfigError(f"duplicate JSON key: {key!r}")
        seen[key] = value
    return seen


def _check_path(path):
    if not isinstance(path, str) or not path:
        raise ConfigError(f"path must be a non-empty string, got {path!r}")
    if path.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", path) or "\\" in path:
        raise ConfigError(f"path must be relative with '/' separators, got {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ConfigError(f"path must not contain empty, '.' or '..' components, got {path!r}")
    return parts[-1]


def _check_file(fname, entry):
    if not isinstance(entry, dict):
        raise ConfigError(f"{fname}: file entry must be an object")
    missing = _REQUIRED_FILE_KEYS - set(entry)
    if missing:
        raise ConfigError(f"{fname}: file missing fields {sorted(missing)}")
    extra = set(entry) - _REQUIRED_FILE_KEYS
    if extra:
        raise ConfigError(f"{fname}: file has unknown fields {sorted(extra)}")
    repo = entry["repo"]
    if (not isinstance(repo, str) or not repo or repo != repo.strip()
            or repo.startswith("/") or repo.endswith("/") or repo.count("/") != 1):
        raise ConfigError(f"{fname}: repo must be 'owner/name', got {repo!r}")
    revision = entry["revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ConfigError(f"{fname}: revision must be a 40-hex commit sha, got {revision!r}")
    _check_path(entry["path"])
    size = entry["size"]
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ConfigError(f"{fname}: size must be a positive integer, got {size!r}")
    sha = entry["sha256"]
    if sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
        raise ConfigError(f"{fname}: sha256 must be null or 64 hex chars, got {sha!r}")


def validate_config(cfg):
    if not isinstance(cfg, dict) or not cfg:
        raise ConfigError("config must be a non-empty object of model profiles")
    for name, profile in cfg.items():
        if not isinstance(profile, dict):
            raise ConfigError(f"{name}: profile must be an object")
        missing = _REQUIRED_MODEL_KEYS - set(profile)
        if missing:
            raise ConfigError(f"{name}: profile missing fields {sorted(missing)}")
        extra = set(profile) - _REQUIRED_MODEL_KEYS
        if extra:
            raise ConfigError(f"{name}: profile has unknown fields {sorted(extra)}")
        if not isinstance(profile["setup_model"], str) or not profile["setup_model"]:
            raise ConfigError(f"{name}: setup_model must be a non-empty string")
        dir_flag = profile["dir_flag"]
        if not isinstance(dir_flag, str) or not dir_flag.startswith("--") or len(dir_flag) <= 2:
            raise ConfigError(f"{name}: dir_flag must be a CLI flag like '--model-dir', got {dir_flag!r}")
        config = profile["config"]
        if (not isinstance(config, str) or not config.endswith(".json") or "/" in config
                or config.startswith(".")):
            raise ConfigError(f"{name}: config must be a bare '<name>.json', got {config!r}")
        setup_args = profile["setup_args"]
        if not isinstance(setup_args, list) or not all(isinstance(x, str) and x for x in setup_args):
            raise ConfigError(f"{name}: setup_args must be a list of non-empty strings")
        files = profile["files"]
        if not isinstance(files, list) or not files:
            raise ConfigError(f"{name}: files must be a non-empty list")
        basenames = {}
        for i, entry in enumerate(files):
            fname = f"{name}.files[{i}]"
            _check_file(fname, entry)
            base = entry["path"].rsplit("/", 1)[-1]
            if base in basenames:
                raise ConfigError(f"{fname}: duplicate file name {base!r} (also in {basenames[base]})")
            basenames[base] = fname
    return cfg


def load_profiles():
    if not CONFIG_PATH.is_file():
        raise ConfigError(f"config not found: {CONFIG_PATH}")
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    try:
        cfg = json.loads(raw, object_pairs_hook=_pairs_no_dupes)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON: {exc}") from exc
    return validate_config(cfg)


def load_profile(name):
    cfg = load_profiles()
    if name not in cfg:
        known = ", ".join(sorted(cfg)) or "<none>"
        raise ConfigError(f"unknown model profile {name!r} (known: {known})")
    return cfg[name]


def get_token():
    """Read HF_TOKEN from the environment.  Never print or log it."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RemoteError("HF_TOKEN is not set (export HF_TOKEN=<token>)")
    return token


# --------------------------------------------------------------------------- #
# HTTP: redirect-safe resolving (token never leaves its origin)
# --------------------------------------------------------------------------- #

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # never auto-follow: resolve() handles Location manually


_OPENER = urllib.request.build_opener(_NoRedirect)


def origin(url):
    parts = urlsplit(url)
    if parts.scheme not in _DEFAULT_PORTS:
        raise RemoteError(f"unsupported URL scheme in {parts.scheme!r}")
    host = (parts.hostname or "").lower()
    if not host:
        raise RemoteError("URL has no host")
    port = parts.port if parts.port is not None else _DEFAULT_PORTS[parts.scheme]
    return (parts.scheme, host, port)


def same_origin(a, b):
    return origin(a) == origin(b)


def _open(req):
    try:
        return _OPENER.open(req, timeout=HTTP_TIMEOUT)
    except urllib.error.HTTPError as exc:
        return exc  # 3xx (redirects) and >=4xx arrive here; caller inspects status
    # genuine network failures (DNS, refused, timeout) propagate as URLError


def resolve(url, token):
    """Follow redirects manually, at most MAX_REDIRECTS of them.

    The Authorization header is only (re-)attached while the redirect chain
    stays on the origin that first received it; cross-origin hops get no
    token.  Returns (final_url, http.client.HTTPResponse-or-HTTPError).
    """
    current = url
    carry_token = bool(token)
    for _hop in range(MAX_REDIRECTS + 1):
        req = urllib.request.Request(current, method="HEAD")
        req.add_header("User-Agent", USER_AGENT)
        if token and carry_token:
            req.add_header("Authorization", f"Bearer {token}")
        resp = _open(req)
        status = getattr(resp, "status", resp.code)
        if status in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            if not location:
                raise RemoteError(f"redirect {status} without Location at {current}")
            nxt = urljoin(current, location)
            if carry_token and not same_origin(current, nxt):
                carry_token = False  # cross-origin: never send the token there
            resp.close()
            current = nxt
            continue
        return current, resp
    raise RemoteError(f"more than {MAX_REDIRECTS} redirects while resolving {url}")


def _parse_sha256(value):
    if not value:
        return None
    text = value.strip().strip('"')
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    return text if re.fullmatch(r"[0-9a-fA-F]{64}", text) else None


def _fetch_hf_metadata(entry, token):
    """GET the HF tree API (same origin as the token) for size + LFS sha256."""
    directory = entry["path"].rsplit("/", 1)[0] if "/" in entry["path"] else ""
    url = f"{HF_BASE}/api/models/{entry['repo']}/tree/{entry['revision']}?recursive=true"
    if directory:
        url += "&path=" + urllib.request.quote(directory)
    req = urllib.request.Request(url)
    req.add_header("User-Agent", USER_AGENT)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    for item in items:
        if item.get("path") == entry["path"]:
            lfs = item.get("lfs") or {}
            size = lfs.get("size", item.get("size"))
            # HF reports the LFS oid as "sha256:<hex>"; normalise it the same
            # way ETags are handled so file_info always yields a bare digest.
            return size, _parse_sha256(lfs.get("oid"))
    raise RemoteError(f"file {entry['path']!r} not found in repo {entry['repo']} "
                      f"at revision {entry['revision']}")


def file_info(entry, token):
    """Real size + SHA256 for one JSON file entry, via a fixed revision.

    HEAD-resolves the download URL (redirects handled by resolve(), token
    never leaves its origin) and cross-checks with the HF tree API on the
    same origin.  Returns repo/revision/path/size/sha256 + final URL.
    """
    resolve_url = (f"{HF_BASE}/{entry['repo']}/resolve/{entry['revision']}/"
                   + urllib.request.quote(entry["path"]))
    final_url, resp = resolve(resolve_url, token)
    try:
        status = getattr(resp, "status", resp.code)
        if status != 200:
            raise RemoteError(f"metadata HEAD for {entry['path']} returned HTTP {status}")
        head_size = resp.headers.get("Content-Length") or resp.headers.get("X-Linked-Size")
        head_sha = _parse_sha256(resp.headers.get("ETag")) or _parse_sha256(resp.headers.get("X-Linked-ETag"))
    finally:
        resp.close()

    api_size, api_sha = _fetch_hf_metadata(entry, token)
    size = api_size if api_size is not None else head_size
    sha = api_sha if api_sha is not None else head_sha

    try:
        size = int(size)
    except (TypeError, ValueError) as exc:
        raise RemoteError(f"could not determine real size of {entry['path']}") from exc
    if head_size is not None:
        try:
            if int(head_size) != size:
                raise RemoteError(f"size disagreement for {entry['path']}: HEAD says {head_size}, "
                                  f"tree API says {size}")
        except ValueError:
            pass
    if entry["size"] is not None and size != entry["size"]:
        raise RemoteError(f"size mismatch for {entry['path']}: config says {entry['size']}, "
                          f"Hugging Face says {size}")
    if sha is None:
        raise RemoteError(f"Hugging Face did not report a sha256 for {entry['path']}")
    sha = sha.lower()

    return {
        "repo": entry["repo"],
        "revision": entry["revision"],
        "path": entry["path"],
        "size": size,
        "sha256": sha,
        "url": resolve_url,
        "final_url": final_url,
    }


# --------------------------------------------------------------------------- #
# memory budget gate (T4): memfd and tmpfs share ONE pool -- never double count
# --------------------------------------------------------------------------- #

BUFFER_MARGIN = 2 * 1024**3      # download/verify in-flight buffers
GENERATED_MARGIN = 4 * 1024**3   # tokenizer/pack/etc. files Maya will generate
OVERHEAD_MARGIN = 8 * 1024**3    # Maya install + runtime overhead

_UNLIMITED = 1 << 60             # cgroup page-counter max / "max"


def _read_meminfo():
    """/proc/meminfo entries in bytes."""
    info = {}
    with open("/proc/meminfo", "r") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[-1] == "kB":
                info[key.strip()] = int(parts[0]) * 1024
    if "MemAvailable" not in info:
        raise RemoteError("/proc/meminfo has no MemAvailable")
    return info


def _cgroup_memory():
    """(limit, usage) in bytes from cgroup v2 then v1; (None, None) = no limit.

    v1 (this kernel family): /sys/fs/cgroup/memory + the path from
    /proc/self/cgroup.  A limit >= 2**60 counts as unlimited.  v2:
    memory.max "max" counts as unlimited.
    """
    v2_path = v1_path = None
    try:
        with open("/proc/self/cgroup") as fh:
            for line in fh:
                fields = line.rstrip("\n").split(":", 2)
                if len(fields) < 3:
                    continue
                controllers, path = fields[1], fields[2]
                if controllers == "":
                    v2_path = path
                elif "memory" in controllers.split(","):
                    v1_path = path
    except OSError:
        pass

    if v2_path is not None:
        base = Path("/sys/fs/cgroup")
        cur = base / v2_path.lstrip("/")
        while True:
            try:
                text = (cur / "memory.max").read_text().strip()
            except OSError:
                text = None
            if text is not None:
                if text == "max":
                    return None, None
                try:
                    limit = int(text)
                    usage = int((cur / "memory.current").read_text().strip())
                    return (None, None) if limit >= _UNLIMITED else (limit, usage)
                except (OSError, ValueError):
                    return None, None
            if cur == base:
                return None, None
            cur = cur.parent

    if v1_path is not None:
        base = Path("/sys/fs/cgroup/memory")
        cur = base / v1_path.lstrip("/")
        if not cur.is_dir():
            cur = base
        try:
            limit = int((cur / "memory.limit_in_bytes").read_text().strip())
            usage = int((cur / "memory.usage_in_bytes").read_text().strip())
        except (OSError, ValueError):
            return None, None
        return (None, usage) if limit >= _UNLIMITED else (limit, usage)
    return None, None


def _shm_stats(path="/dev/shm"):
    """(total, available) bytes of a tmpfs mount."""
    st = os.statvfs(path)
    return st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize


def _gib(n):
    return f"{n / 1024**3:.1f} GiB"


def check_memory(total_bytes, reserve_gib=30, *,
                 buffers=BUFFER_MARGIN, generated=GENERATED_MARGIN,
                 overhead=OVERHEAD_MARGIN):
    """RAM budget gate -- must run before any download.  RAM only, never disk.

    The pool check takes min(MemAvailable, cgroup available): memfd pages,
    tmpfs files and page cache all draw from the same memory, so MemAvailable
    (which already nets out other processes and counts reclaimable cache)
    and the cgroup budget are alternatives, never summed.  Separately, the
    files Maya generates (tokenizer/pack/...) land under /dev/shm, so their
    size must also fit the tmpfs mount's own capacity.  Raises RemoteError
    (naming required/available/limit/missing) unless everything fits with
    reserve_gib to spare.
    """
    meminfo = _read_meminfo()
    mem_available = meminfo["MemAvailable"]
    reclaimable = (max(meminfo.get("Cached", 0) - meminfo.get("Shmem", 0), 0)
                   + meminfo.get("SReclaimable", 0))
    cg_limit, cg_usage = _cgroup_memory()
    shm_total, shm_avail = _shm_stats()

    need = total_bytes + buffers + generated + overhead
    reserve = reserve_gib * 1024**3
    candidates = [("MemAvailable", mem_available)]
    if cg_limit is not None:
        candidates.append(("cgroup", max(cg_limit - (cg_usage or 0), 0)))
    pool_name, pool_avail = min(candidates, key=lambda kv: kv[1])
    budget = pool_avail - reserve

    parts = {
        "weights": total_bytes, "buffers": buffers, "generated": generated,
        "overhead": overhead, "reserve": reserve, "need": need,
        "need_with_reserve": need + reserve,
        "mem_available": mem_available, "reclaimable_cache": reclaimable,
        "cgroup_limit": cg_limit, "cgroup_usage": cg_usage,
        "cgroup_available": cg_limit - cg_usage if cg_limit is not None else None,
        "pool": pool_name, "pool_available": pool_avail, "budget": budget,
        "shm_total": shm_total, "shm_available": shm_avail,
    }

    missing = need - budget
    if missing > 0:
        limit_desc = (f"unlimited" if cg_limit is None
                      else f"{_gib(cg_limit)} (used {_gib(cg_usage or 0)})")
        raise RemoteError(
            f"insufficient memory: need {_gib(need)} (weights {_gib(total_bytes)}"
            f" + buffers {_gib(buffers)} + generated {_gib(generated)}"
            f" + overhead {_gib(overhead)}) + {_gib(reserve)} reserve"
            f" = {_gib(need + reserve)}; available {_gib(pool_avail)} ({pool_name}"
            f" = min(MemAvailable {_gib(mem_available)}, cgroup {limit_desc}))"
            f"; missing {_gib(missing)} -- refusing to download (RAM only, "
            "no disk fallback)")
    if generated > shm_avail:
        raise RemoteError(
            f"insufficient tmpfs space: generated files need {_gib(generated)} "
            f"but /dev/shm has only {_gib(shm_avail)} of {_gib(shm_total)} free "
            "-- refusing to download")
    return parts


# --------------------------------------------------------------------------- #
# memfd chunked download (RAM only, never ordinary disk)
# --------------------------------------------------------------------------- #

def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        if written <= 0:
            raise RemoteError(f"pwrite returned {written} at offset {offset}")
        view = view[written:]
        offset += written


def _sha256_fd(fd, size):
    digest = hashlib.sha256()
    offset = 0
    while offset < size:
        block = os.pread(fd, min(HASH_BLOCK, size - offset), offset)
        if not block:
            raise RemoteError(f"memfd shrank: expected {size} bytes, hit EOF at {offset}")
        digest.update(block)
        offset += len(block)
    return digest.hexdigest()


def _resolve_final(spec, state):
    """The current signed download URL; re-resolved on demand (e.g. after 403)."""
    if not state.get("final_url"):
        final, resp = resolve(spec["url"], spec.get("token"))
        try:
            status = getattr(resp, "status", resp.code)
            if status != 200:
                raise RemoteError(f"resolving {spec['url']} returned HTTP {status}")
        finally:
            resp.close()
        state["final_url"] = final
    return state["final_url"]


def _parse_retry_after(value):
    if not value:
        return RETRY_BACKOFF
    try:
        return min(max(float(value), 0.1), RETRY_CAP)
    except ValueError:
        return min(5.0, RETRY_CAP)  # HTTP-date form: fixed short wait


def _backoff(attempt):
    time.sleep(min(RETRY_BACKOFF * (2 ** (attempt - 1)), RETRY_CAP))


def _monitor(state, stop, label):
    while not stop.wait(REPORT_EVERY):
        with state["lock"]:
            done = state["done"]
        total = state["total"]
        elapsed = max(time.monotonic() - state["t0"], 1e-6)
        speed = done / elapsed
        eta = (total - done) / speed if speed > 0 and done < total else 0.0
        print(f"[{label}] {done}/{total} bytes ({100.0 * done / max(total, 1):.1f}%) "
              f"{speed / (1024 * 1024):.1f} MiB/s ETA {eta:.0f}s", flush=True)


def fetch_range(spec, start, end, fd, state, stop_event=None):
    """Download bytes [start, end] (inclusive) of spec into fd at offset start.

    Requires HTTP 206 + matching Content-Range + the exact byte count.
    Retries: 403 (after re-resolving the download URL), 429 (per Retry-After),
    5xx, timeouts and dropped connections -- at most MAX_RETRIES attempts.
    200, 404 and 416 are fatal.  stop_event (set by SIGINT/SIGTERM) aborts
    promptly between reads and retries.
    """
    total = end - start + 1
    reason = "unknown"
    for attempt in range(1, MAX_RETRIES + 1):
        if stop_event is not None and stop_event.is_set():
            raise RemoteError("download interrupted by signal")
        added = 0
        ok = False
        try:
            req = urllib.request.Request(_resolve_final(spec, state))
            req.add_header("User-Agent", USER_AGENT)
            req.add_header("Range", f"bytes={start}-{end}")
            resp = _open(req)
            status = getattr(resp, "status", resp.code)
            if status != 206:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After")) \
                    if status == 429 else None
                resp.close()
                if status == 200:
                    raise _FatalHTTP(f"server ignored Range (HTTP 200) for bytes {start}-{end}")
                if status in (404, 416):
                    raise _FatalHTTP(f"HTTP {status} for bytes {start}-{end}")
                if status == 403:
                    state["final_url"] = None  # signed URL expired: resolve again
                    reason = "HTTP 403"
                    _backoff(attempt)
                    continue
                if status == 429:
                    reason = f"HTTP 429 (Retry-After {retry_after:.0f}s)"
                    time.sleep(retry_after)
                    continue
                if 500 <= status < 600:
                    reason = f"HTTP {status}"
                    _backoff(attempt)
                    continue
                raise _FatalHTTP(f"unexpected HTTP {status} for bytes {start}-{end}")
            content_range = resp.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {start}-{end}/"):
                resp.close()
                reason = f"bad Content-Range {content_range!r}"
                _backoff(attempt)
                continue
            offset = start
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise RemoteError("download interrupted by signal")
                block = resp.read(READ_BLOCK)
                if not block:
                    break
                _pwrite_all(fd, block, offset)
                offset += len(block)
                added += len(block)
                with state["lock"]:
                    state["done"] += len(block)
            resp.close()
            if offset - start != total:
                reason = f"short read {offset - start}/{total} bytes"
                _backoff(attempt)
                continue
            ok = True
            return
        except _FatalHTTP:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            _backoff(attempt)
        finally:
            if not ok and added:
                with state["lock"]:
                    state["done"] -= added
    raise RemoteError(f"chunk bytes {start}-{end} failed after {MAX_RETRIES} attempts "
                      f"(last: {reason})")


def _download_all(spec, fd, size, workers, chunk, state, stop_event=None):
    if size <= 0:
        raise RemoteError(f"file size must be positive, got {size}")
    ranges = [(s, min(s + chunk - 1, size - 1)) for s in range(0, size, chunk)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
        futures = [pool.submit(fetch_range, spec, s, e, fd, state, stop_event)
                   for s, e in ranges]
        for future in futures:
            future.result()
    return _sha256_fd(fd, size)


def fetch_file(spec, workers=4, chunk=16 * 1024 * 1024, stop_event=None):
    """Download one file into a fresh memfd; verify full-file sha256.

    Returns (fd, sha256).  One sha256 mismatch triggers exactly one full
    re-download; a second mismatch stops.  The fd is only returned once the
    checksum verifies, so Maya never sees an unverified file.
    """
    size = spec["size"]
    expected = (spec.get("sha256") or "").lower()
    if re.fullmatch(r"[0-9a-f]{64}", expected or "") is None:
        raise RemoteError(f"no verified sha256 in spec for {spec.get('path')!r}; "
                          "refusing to download without verification")
    basename = spec["path"].rsplit("/", 1)[-1]
    fd = _memfd_create(f"maya-remote-{basename}")
    os.ftruncate(fd, size)
    state = {"done": 0, "lock": threading.Lock(), "total": size,
             "t0": time.monotonic(), "final_url": None}
    stop = threading.Event()
    monitor = threading.Thread(target=_monitor, args=(state, stop, basename), daemon=True)
    monitor.start()
    try:
        sha = _download_all(spec, fd, size, workers, chunk, state, stop_event)
        if sha != expected:
            print(f"[{basename}] sha256 mismatch: got {sha}, want {expected}; "
                  "re-downloading once", flush=True)
            with state["lock"]:
                state["done"] = 0
                state["t0"] = time.monotonic()
            state["final_url"] = None
            os.ftruncate(fd, 0)
            os.ftruncate(fd, size)
            sha = _download_all(spec, fd, size, workers, chunk, state, stop_event)
            if sha != expected:
                raise RemoteError(f"sha256 mismatch after re-download: got {sha}, "
                                  f"want {expected}")
        elapsed = time.monotonic() - state["t0"]
        print(f"[{basename}] verified {size} bytes in {elapsed:.1f}s "
              f"(sha256 {sha[:12]}...)", flush=True)
        return fd, sha
    finally:
        stop.set()
        monitor.join(timeout=2.0)


# --------------------------------------------------------------------------- #
# Maya installer (T6): ./maya.sh --setup ... --model-dir <memory dir>
# --------------------------------------------------------------------------- #

MAYA_ROOT = HERE.parent
# MAYA_REMOTE_MAYA_SH exists for hermetic tests only; production uses maya.sh.
MAYA_SH = (Path(os.environ["MAYA_REMOTE_MAYA_SH"])
           if os.environ.get("MAYA_REMOTE_MAYA_SH") else MAYA_ROOT / "maya.sh")
_INSTALL_DOWNLOAD_RE = re.compile(r"\bdownloading\b", re.IGNORECASE)


def install_command(profile, name):
    """Maya's setup for one profile, entirely from the JSON -- no hardcoding.

    [./maya.sh, --setup, --model <setup_model>, <dir_flag> /dev/shm/maya-remote/<name>,
     <setup_args...>, --no-start, --yes]  -- a list for subprocess (no shell).
    """
    model_dir = LINK_ROOT / name
    return [str(MAYA_SH), "--setup",
            "--model", profile["setup_model"],
            profile["dir_flag"], str(model_dir),
            *profile["setup_args"],
            "--no-start", "--yes"]


def run_install(cmd, log_path):
    """Run Maya's installer without a shell, streaming output to the console
    and an in-memory log (/dev/shm).  Any exit code != 0 stops the launcher.
    Returns lines mentioning downloading, for the caller to inspect."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for raw in iter(proc.stdout.readline, b""):
                sys.stdout.buffer.write(raw)
                sys.stdout.buffer.flush()
                log.write(raw)
            proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if proc.returncode != 0:
        raise RemoteError(f"installer failed with exit code {proc.returncode} "
                          f"(log: {log_path})")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return [line.strip() for line in text.splitlines()
            if _INSTALL_DOWNLOAD_RE.search(line)]


# --------------------------------------------------------------------------- #
# Maya serve (T7): ./maya.sh --config <config> --port <port>
# --------------------------------------------------------------------------- #

def serve_command(profile, port):
    """Start the installed config: config name from the JSON, port from --port.

    Starting an installed config ignores setup flags; the model is read from
    the config's --model path, i.e. our symlinks into the memfds.
    """
    return [str(MAYA_SH), "--config", profile["config"], "--port", str(port)]


def run_server(cmd, sigstate):
    """Start Maya and keep the launcher alive for as long as it runs.

    Every SIGINT/SIGTERM arriving at the launcher is forwarded to Maya once
    (repeating the same signal is what a shutdown race would turn fatal);
    the launcher returns only after Maya has fully exited, with Maya's
    actual exit status (negative if Maya died from a signal).  The memfds
    and symlinks stay untouched until then (cleaned by the caller's finally).
    """
    proc = subprocess.Popen(cmd)
    forwarded = None
    while True:
        done = proc.poll()
        if done is not None:
            return done
        sigstate.stop.wait(0.5)
        signum = sigstate.signum
        if signum is not None and signum != forwarded and proc.poll() is None:
            forwarded = signum
            try:
                proc.send_signal(signum)
            except ProcessLookupError:
                pass


# --------------------------------------------------------------------------- #
# in-memory directory and symlinks (T5): /dev/shm/maya-remote/<profile>/
# --------------------------------------------------------------------------- #

LINK_ROOT = Path("/dev/shm/maya-remote")


def _link_target(fd):
    return f"/proc/{os.getpid()}/fd/{fd}"


def _links_valid(directory):
    """True if every symlink in directory still points at a live fd."""
    links = [p for p in directory.iterdir() if p.is_symlink()]
    return bool(links) and all(os.path.exists(os.readlink(p)) for p in links)


def link_dir(profile_name, specs, fds):
    """Create LINK_ROOT/<profile_name>/ with one symlink per model file.

    Every symlink targets /proc/<this pid>/fd/<fd> so Maya opens the memfd
    through the filesystem without any copy.  A directory holding only
    valid links to a live instance refuses a second start; stale links are
    cleaned up first.  Other profiles' directories are never touched.
    Returns the directory path; the caller must hold the fds open.
    """
    if len(specs) != len(fds):
        raise RemoteError(f"link_dir: {len(specs)} specs but {len(fds)} fds")
    directory = LINK_ROOT / profile_name
    if directory.exists():
        if _links_valid(directory):
            raise RemoteError(
                f"instance already running: {directory} holds valid links to a "
                "live memfd instance; refusing to start a second one")
        shutil.rmtree(directory)  # stale instance of the SAME profile only
    LINK_ROOT.mkdir(parents=True, exist_ok=True)
    directory.mkdir()
    try:
        for spec, fd in zip(specs, fds):
            name = spec["path"].rsplit("/", 1)[-1]
            link = directory / name
            os.symlink(_link_target(fd), link)
            with open(link, "rb") as fh:  # must read the memfd through the link
                if not fh.read(1):
                    raise RemoteError(f"symlink {link} reads empty")
    except OSError as exc:
        shutil.rmtree(directory, ignore_errors=True)
        raise RemoteError(f"link_dir failed: {exc}") from exc
    return directory


def unlink_dir(directory):
    """Remove this instance's directory only; tolerate concurrent removal."""
    if directory is not None:
        shutil.rmtree(directory, ignore_errors=True)


def close_fds(fds):
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


class _SignalState:
    def __init__(self):
        self.stop = threading.Event()
        self.signum = None


def install_signal_handlers(sigstate):
    """SIGINT/SIGTERM set the stop event instead of raising; returns old map."""

    def handler(signum, _frame):
        sigstate.signum = signum
        sigstate.stop.set()

    return {sig: signal.signal(sig, handler)
            for sig in (signal.SIGINT, signal.SIGTERM)}


def restore_signal_handlers(prev):
    for sig, old in prev.items():
        signal.signal(sig, old)


def hold_until_signal(stop_event):
    """Block the launcher while it holds the memfds, until the stop event."""
    while not stop_event.wait(0.5):
        pass


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(f"usage: {Path(sys.argv[0]).name} <profile> [--port N] [--dry-run]")
        return 2
    if argv[-1] == "--dry-run":
        argv, dry_run = argv[:-1], True
    else:
        dry_run = False
    port = 8080
    if "--port" in argv:
        i = argv.index("--port")
        try:
            port = int(argv[i + 1])
            del argv[i:i + 2]
        except (IndexError, ValueError):
            print("error: --port needs an integer", file=sys.stderr)
            return 2
    if len(argv) != 1:
        print("error: exactly one profile per launcher run", file=sys.stderr)
        return 2
    name = argv[0]
    profile = load_profile(name)
    token = os.environ.get("HF_TOKEN", "").strip() or None
    if token is None and not dry_run:
        print("[maya-remote] HF_TOKEN not set: downloading anonymously (public repos only)")
    specs = [dict(file_info(entry, token), token=token)
             for entry in profile["files"]]
    parts = check_memory(sum(s["size"] for s in specs))
    cmd = install_command(profile, name)
    serve = serve_command(profile, port)
    print(f"[{name}] files:")
    for s in specs:
        print(f"  {s['path']}: {s['size']} bytes, sha256 {s['sha256'][:16]}...")
    print(f"[{name}] memory: need {_gib(parts['need_with_reserve'])} of "
          f"{_gib(parts['pool_available'])} available ({parts['pool']}), "
          f"/dev/shm free {_gib(parts['shm_available'])}")
    print(f"[{name}] install: {' '.join(cmd)}")
    print(f"[{name}] serve:   {' '.join(serve)}")
    if dry_run:
        return 0
    sigstate = _SignalState()
    prev = install_signal_handlers(sigstate)
    fds, directory = [], None
    try:
        for spec in specs:
            fd, _sha = fetch_file(spec, stop_event=sigstate.stop)
            fds.append(fd)
        directory = link_dir(name, specs, fds)
        print(f"[{name}] holding {len(fds)} memfd(s) via {directory}", flush=True)
        log_path = LINK_ROOT / f"install-{name}.log"
        suspects = run_install(cmd, log_path)
        if suspects:
            print(f"[{name}] NOTE installer output mentions downloading "
                  f"({len(suspects)} lines) -- see {log_path}", flush=True)
        print(f"[{name}] install complete; starting Maya", flush=True)
        code = run_server(serve, sigstate)
        print(f"[{name}] Maya exited with status {code}; cleaning up", flush=True)
        return code
    finally:
        restore_signal_handlers(prev)
        unlink_dir(directory)
        close_fds(fds)
    return (128 + sigstate.signum) if sigstate.signum else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RemoteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
