#!/usr/bin/env python3
"""T8 acceptance tests for tools/maya_remote.py.

Only the Python standard library is used: unittest plus local HTTP test
servers on 127.0.0.1 (no third-party packages, no external network).
All test data lives in memfds and /dev/shm -- nothing lands on disk.

Covers the 13 required areas:
  1. JSON config reading            8. memfd creation and reading
  2. file info parsing              9. symlink read from another process
  3. token never leaks             10. stopping on insufficient memory
  4. cross-origin redirects        11. live-instance conflict
  5. HTTP Range downloads          12. cleanup after abnormal exit
  6. 403/429/5xx retries           13. SIGINT and SIGTERM cleanup
  7. sha256 verification

Run:  python3 tools/test_maya_remote.py
"""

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
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import maya_remote as mr  # noqa: E402

TOKEN = "hf_T8TEST_SECRET_must_not_leak"
REV_A = "a" * 40
REV_B = "b" * 40
DATA = os.urandom(8 * 1024 * 1024)          # 8 MiB random weights stand-in
SHA = hashlib.sha256(DATA).hexdigest()
WRONG_SHA = hashlib.sha256(b"not the data").hexdigest()
SCRATCH_ROOT = Path("/dev/shm/maya-remote-t8tests") / f"p{os.getpid()}"


def setUpModule():
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)


def tearDownModule():
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


class _Patch:
    """Attribute patch with guaranteed restore."""

    def __init__(self, obj, name, value):
        self.obj, self.name, self.value = obj, name, value
        self.old = getattr(obj, name)

    def __enter__(self):
        setattr(self.obj, self.name, self.value)
        return self

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self.old)
        return False


def _good_profile(name="t8-selftest", files=None):
    return {
        "setup_model": name,
        "dir_flag": "--model-dir",
        "config": f"maya-{name}.json",
        "setup_args": ["--context", "32768", "--no-vision",
                       "--drafting", "off", "--ablation", "off"],
        "files": files if files is not None else [{
            "repo": "owner/repo", "revision": REV_A,
            "path": "dir/weights.gguf", "size": len(DATA), "sha256": SHA,
        }],
    }


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def _memfd_with(data):
    fd = mr._memfd_create("t8-test")
    os.ftruncate(fd, len(data))
    if data:
        mr._pwrite_all(fd, data, 0)
    return fd


def _read_fd(fd, size):
    return os.pread(fd, size, 0)


class MockHF:
    """huggingface.co stand-in: two local origins (api + cdn).

    The 'hf' server answers /resolve/ HEADs with a 302 to the 'cdn' server
    (a different origin: different port) and serves the tree API.  The 'cdn'
    server serves Range GETs.  Every Authorization header seen is recorded;
    per-path failure programmes drive the retry tests.
    """

    def __init__(self, data, sha):
        self.data, self.sha = data, sha
        self.tree_oid = sha
        self.head_etag = True
        self.tree_size_delta = 0
        self.hf_log = []       # (kind, path, auth|None)
        self.cdn_gets = []     # (path, auth|None, range|None)
        self.cdn_heads = []    # (path, auth|None)
        self.cdn_plan = {}     # path -> [behaviour, ...] before normal serve
        outer = self

        class HFHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, code, headers=None, body=b""):
                self.send_response(code)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_HEAD(self):
                auth = self.headers.get("Authorization")
                if self.path.startswith("/loop/"):
                    outer.hf_log.append(("loop", self.path, auth))
                    self._reply(302, {"Location":
                                      f"http://127.0.0.1:{outer.hf_port}{self.path}"})
                elif self.path.startswith("/hop/"):
                    outer.hf_log.append(("hop", self.path, auth))
                    self._reply(302, {"Location":
                                      f"http://127.0.0.1:{outer.hf_port}"
                                      f"/owner/repo/resolve/{REV_A}/dir/weights.gguf"})
                elif "/resolve/" in self.path:
                    outer.hf_log.append(("resolve", self.path, auth))
                    filepath = self.path.split("/resolve/", 1)[1].split("/", 1)[1]
                    self._reply(302, {"Location":
                                      f"http://127.0.0.1:{outer.cdn_port}"
                                      f"/cdn/{filepath}"})
                else:
                    self._reply(404)

            def do_GET(self):
                auth = self.headers.get("Authorization")
                if self.path.startswith("/api/models/"):
                    outer.hf_log.append(("tree", self.path, auth))
                    size = len(outer.data) + outer.tree_size_delta
                    lfs = {"size": size}
                    if outer.tree_oid:
                        lfs["oid"] = "sha256:" + outer.tree_oid
                    body = json.dumps([{"path": "dir/weights.gguf",
                                        "size": size, "lfs": lfs}]).encode()
                    self._reply(200, {"Content-Type": "application/json"}, body)
                else:
                    self._reply(404)

        class CDNHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _headers(self, code, extra=None):
                self.send_response(code)
                for key, value in (extra or {}).items():
                    self.send_header(key, value)

            def do_HEAD(self):
                auth = self.headers.get("Authorization")
                outer.cdn_heads.append((self.path, auth))
                extra = {"Content-Length": str(len(outer.data))}
                if outer.head_etag:
                    extra["ETag"] = f'"{outer.sha}"'
                self._headers(200, extra)
                self.end_headers()

            def do_GET(self):
                auth = self.headers.get("Authorization")
                rng = self.headers.get("Range")
                outer.cdn_gets.append((self.path, auth, rng))
                plan = outer.cdn_plan.get(self.path) or []
                behaviour = plan.pop(0) if plan else "serve"
                m = re.match(r"bytes=(\d+)-(\d+)", rng or "")
                start, end = ((int(m.group(1)), int(m.group(2))) if m
                              else (0, len(outer.data) - 1))
                if behaviour == "403":
                    self._headers(403, {"Content-Length": "0"})
                    self.end_headers()
                elif behaviour == "429":
                    self._headers(429, {"Content-Length": "0",
                                        "Retry-After": "0.2"})
                    self.end_headers()
                elif behaviour == "503":
                    self._headers(503, {"Content-Length": "0"})
                    self.end_headers()
                elif behaviour == "404":
                    self._headers(404, {"Content-Length": "0"})
                    self.end_headers()
                elif behaviour == "200":  # server ignores Range entirely
                    self._headers(200, {"Content-Length": str(len(outer.data))})
                    self.end_headers()
                    self.wfile.write(outer.data)
                elif behaviour == "badrange":
                    self._headers(206, {"Content-Range":
                                        f"bytes {start}-{end + 999}/{len(outer.data)}",
                                        "Content-Length": str(end - start + 1)})
                    self.end_headers()
                    self.wfile.write(outer.data[start:end + 1])
                elif behaviour == "reset":  # honest header, truncated body
                    self._headers(206, {"Content-Range":
                                        f"bytes {start}-{end}/{len(outer.data)}",
                                        "Content-Length": str(end - start + 1)})
                    self.end_headers()
                    half = (end - start + 1) // 2
                    self.wfile.write(outer.data[start:start + half])
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    payload = outer.data[start:end + 1]
                    self._headers(206, {"Content-Range":
                                        f"bytes {start}-{end}/{len(outer.data)}",
                                        "Content-Length": str(len(payload)),
                                        "ETag": f'"{outer.sha}"'})
                    self.end_headers()
                    self.wfile.write(payload)

        self.hf_srv = ThreadingHTTPServer(("127.0.0.1", 0), HFHandler)
        self.cdn_srv = ThreadingHTTPServer(("127.0.0.1", 0), CDNHandler)
        self.hf_port = self.hf_srv.server_address[1]
        self.cdn_port = self.cdn_srv.server_address[1]
        for srv in (self.hf_srv, self.cdn_srv):
            threading.Thread(target=srv.serve_forever, daemon=True).start()

    @property
    def hf_base(self):
        return f"http://127.0.0.1:{self.hf_port}"

    @property
    def cdn_base(self):
        return f"http://127.0.0.1:{self.cdn_port}"

    def resolve_url(self, repo="owner/repo", rev=REV_A, path="dir/weights.gguf"):
        return f"{self.hf_base}/{repo}/resolve/{rev}/{path}"

    def cdn_path(self, path="dir/weights.gguf"):
        return f"/cdn/{path}"

    def close(self):
        for srv in (self.hf_srv, self.cdn_srv):
            srv.shutdown()
            srv.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# --------------------------------------------------------------------------- #
# 1. JSON configuration reading
# --------------------------------------------------------------------------- #

class TestConfig(unittest.TestCase):
    def test_real_config_loads(self):
        cfg = mr.load_profiles()
        self.assertIn("inkling-2-mini", cfg)
        p = cfg["inkling-2-mini"]
        self.assertEqual(p["setup_model"], "inkling-2-mini")
        self.assertEqual(p["dir_flag"], "--model-dir")
        self.assertEqual(p["config"], "maya-inkling-2-mini.json")
        self.assertEqual(p["setup_args"],
                         ["--context", "32768", "--no-vision",
                          "--drafting", "off", "--ablation", "off"])
        self.assertEqual(len(p["files"]), 1)
        f = p["files"][0]
        self.assertEqual(f["size"], 17629759680)
        self.assertIsNone(f["sha256"])  # filled from HF metadata at runtime
        self.assertRegex(f["revision"], r"^[0-9a-f]{40}$")

    def _bad(self, obj=None, raw=None):
        path = SCRATCH_ROOT / "config-bad.json"
        if raw is not None:
            path.write_text(raw, encoding="utf-8")
        else:
            _write_json(path, obj)
        with _Patch(mr, "CONFIG_PATH", path):
            with self.assertRaises(mr.ConfigError):
                mr.load_profiles()

    def test_missing_model_field(self):
        p = _good_profile()
        del p["setup_args"]
        self._bad({"m": p})

    def test_unknown_model_field(self):
        p = _good_profile()
        p["extra"] = 1
        self._bad({"m": p})

    def test_missing_file_field(self):
        f = {"repo": "o/r", "revision": REV_A, "path": "a.gguf", "size": 1}
        self._bad({"m": _good_profile(files=[f])})

    def test_unknown_file_field(self):
        f = {"repo": "o/r", "revision": REV_A, "path": "a.gguf", "size": 1,
             "sha256": None, "x": 1}
        self._bad({"m": _good_profile(files=[f])})

    def test_duplicate_file_name(self):
        files = [{"repo": "o/r1", "revision": REV_A, "path": "d1/a.gguf",
                  "size": 1, "sha256": None},
                 {"repo": "o/r2", "revision": REV_B, "path": "d2/a.gguf",
                  "size": 2, "sha256": None}]
        self._bad({"m": _good_profile(files=files)})

    def test_absolute_path_rejected(self):
        f = {"repo": "o/r", "revision": REV_A, "path": "/abs/a.gguf",
             "size": 1, "sha256": None}
        self._bad({"m": _good_profile(files=[f])})

    def test_dotdot_path_rejected(self):
        f = {"repo": "o/r", "revision": REV_A, "path": "../a.gguf",
             "size": 1, "sha256": None}
        self._bad({"m": _good_profile(files=[f])})

    def test_bad_revision(self):
        f = {"repo": "o/r", "revision": "main", "path": "a.gguf",
             "size": 1, "sha256": None}
        self._bad({"m": _good_profile(files=[f])})

    def test_bad_size(self):
        f = {"repo": "o/r", "revision": REV_A, "path": "a.gguf",
             "size": -5, "sha256": None}
        self._bad({"m": _good_profile(files=[f])})

    def test_bad_sha256(self):
        f = {"repo": "o/r", "revision": REV_A, "path": "a.gguf",
             "size": 1, "sha256": "zz"}
        self._bad({"m": _good_profile(files=[f])})

    def test_bad_dir_flag(self):
        p = _good_profile()
        p["dir_flag"] = "model-dir"
        self._bad({"m": p})

    def test_config_with_slash_rejected(self):
        p = _good_profile()
        p["config"] = "sub/x.json"
        self._bad({"m": p})

    def test_empty_files_rejected(self):
        self._bad({"m": _good_profile(files=[])})

    def test_duplicate_json_key(self):
        self._bad(raw='{"m": {"repo": "o/r", "repo": "o/r2"}}')

    def test_missing_config_file(self):
        with _Patch(mr, "CONFIG_PATH", SCRATCH_ROOT / "no-such.json"):
            with self.assertRaises(mr.ConfigError):
                mr.load_profiles()

    def test_unknown_profile(self):
        path = SCRATCH_ROOT / "cfg-ok.json"
        _write_json(path, {"m": _good_profile()})
        with _Patch(mr, "CONFIG_PATH", path):
            with self.assertRaises(mr.ConfigError):
                mr.load_profile("nope")

    def test_multi_file_multi_repo_valid(self):
        files = [{"repo": "o/r1", "revision": REV_A, "path": "d1/first.gguf",
                  "size": 1, "sha256": None},
                 {"repo": "o/r2", "revision": REV_B, "path": "d2/second.gguf",
                  "size": 2, "sha256": None}]
        path = SCRATCH_ROOT / "cfg-multi.json"
        _write_json(path, {"m": _good_profile(files=files)})
        with _Patch(mr, "CONFIG_PATH", path):
            profile = mr.load_profile("m")
        self.assertEqual(len(profile["files"]), 2)
        self.assertEqual(profile["files"][1]["revision"], REV_B)


# --------------------------------------------------------------------------- #
# origin comparison (used by resolve)
# --------------------------------------------------------------------------- #

class TestOrigin(unittest.TestCase):
    def test_scheme_host_port(self):
        self.assertEqual(mr.origin("https://huggingface.co/x/y"),
                         ("https", "huggingface.co", 443))

    def test_port_makes_origin(self):
        self.assertNotEqual(mr.origin("http://a.example:80/x"),
                            mr.origin("http://a.example:8080/x"))

    def test_default_port_equivalence(self):
        self.assertEqual(mr.origin("https://a.example/x"),
                         mr.origin("https://a.example:443/x"))
        self.assertEqual(mr.origin("http://a.example/x"),
                         mr.origin("http://a.example:80/x"))

    def test_scheme_makes_origin(self):
        self.assertNotEqual(mr.origin("https://a.example/x"),
                            mr.origin("http://a.example/x"))

    def test_host_case_insensitive(self):
        self.assertEqual(mr.origin("https://A.Example/x"),
                         mr.origin("https://a.example/x"))


# --------------------------------------------------------------------------- #
# 3./4. resolve: cross-origin redirects and token hygiene
# --------------------------------------------------------------------------- #

class TestResolve(unittest.TestCase):
    def test_cross_origin_drops_token(self):
        with MockHF(DATA, SHA) as mock:
            final, resp = mr.resolve(mock.resolve_url(), TOKEN)
            try:
                self.assertEqual(getattr(resp, "status", resp.code), 200)
            finally:
                resp.close()
            self.assertTrue(final.startswith(mock.cdn_base))
            self.assertEqual([a for k, _p, a in mock.hf_log if k == "resolve"],
                             ["Bearer " + TOKEN])
            self.assertTrue(mock.cdn_heads)
            self.assertTrue(all(a is None for _p, a in mock.cdn_heads))

    def test_same_origin_keeps_token(self):
        with MockHF(DATA, SHA) as mock:
            _final, resp = mr.resolve(f"{mock.hf_base}/hop/x", TOKEN)
            try:
                self.assertEqual(getattr(resp, "status", resp.code), 200)
            finally:
                resp.close()
            kinds = [(k, a) for k, _p, a in mock.hf_log]
            self.assertIn(("hop", "Bearer " + TOKEN), kinds)
            self.assertIn(("resolve", "Bearer " + TOKEN), kinds)

    def test_no_token_no_header(self):
        with MockHF(DATA, SHA) as mock:
            _final, resp = mr.resolve(mock.resolve_url(), None)
            resp.close()
            self.assertTrue(all(a is None for _k, _p, a in mock.hf_log))
            self.assertTrue(all(a is None for _p, a in mock.cdn_heads))

    def test_redirect_loop_stops(self):
        with MockHF(DATA, SHA) as mock:
            with self.assertRaises(mr.RemoteError) as cm:
                mr.resolve(f"{mock.hf_base}/loop/x", TOKEN)
            self.assertIn("more than 5", str(cm.exception))
            self.assertNotIn(TOKEN, str(cm.exception))  # token never leaks
            self.assertEqual(len([k for k, _p, _a in mock.hf_log if k == "loop"]), 6)


# --------------------------------------------------------------------------- #
# 2. file_info parsing
# --------------------------------------------------------------------------- #

class TestFileInfo(unittest.TestCase):
    def setUp(self):
        self.mock = MockHF(DATA, SHA)
        self.addCleanup(self.mock.close)
        patch = _Patch(mr, "HF_BASE", self.mock.hf_base)
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)
        self.entry = {"repo": "owner/repo", "revision": REV_A,
                      "path": "dir/weights.gguf", "size": len(DATA),
                      "sha256": None}

    def test_parses_size_and_sha(self):
        info = mr.file_info(self.entry, TOKEN)
        self.assertEqual(info["size"], len(DATA))
        self.assertEqual(info["sha256"], SHA)
        self.assertEqual(info["path"], "dir/weights.gguf")
        self.assertIn("/resolve/", info["url"])

    def test_final_url_is_cdn_origin(self):
        info = mr.file_info(self.entry, TOKEN)
        self.assertTrue(info["final_url"].startswith(self.mock.cdn_base))

    def test_size_mismatch_with_config(self):
        with self.assertRaises(mr.RemoteError) as cm:
            mr.file_info(dict(self.entry, size=len(DATA) + 1), TOKEN)
        self.assertIn("size mismatch", str(cm.exception))
        self.assertNotIn(TOKEN, str(cm.exception))

    def test_size_disagreement_head_vs_tree(self):
        self.mock.tree_size_delta = 7
        with self.assertRaises(mr.RemoteError) as cm:
            mr.file_info(self.entry, TOKEN)
        self.assertIn("disagreement", str(cm.exception))
        self.assertNotIn(TOKEN, str(cm.exception))

    def test_missing_sha_rejected(self):
        self.mock.tree_oid = None
        self.mock.head_etag = False
        with self.assertRaises(mr.RemoteError) as cm:
            mr.file_info(self.entry, TOKEN)
        self.assertIn("sha256", str(cm.exception))

    def test_anonymous_metadata(self):
        info = mr.file_info(self.entry, None)
        self.assertEqual(info["sha256"], SHA)
        self.assertTrue(all(a is None for _p, a in self.mock.cdn_heads))


# --------------------------------------------------------------------------- #
# 10. memory gate
# --------------------------------------------------------------------------- #

GIB = 1024 ** 3


class TestMemoryGate(unittest.TestCase):
    def _patch_host(self, mem_avail, cgroup, shm):
        patches = [
            _Patch(mr, "_read_meminfo",
                   lambda: {"MemAvailable": mem_avail, "Cached": 0,
                            "Shmem": 0, "SReclaimable": 0}),
            _Patch(mr, "_cgroup_memory", lambda: cgroup),
            _Patch(mr, "_shm_stats", lambda path="/dev/shm": shm),
        ]
        for patch in patches:
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def test_insufficient_memory_stops(self):
        self._patch_host(8 * GIB, (20 * GIB, 2 * GIB),
                         (100 * GIB, 100 * GIB))
        with self.assertRaises(mr.RemoteError) as cm:
            mr.check_memory(50 * GIB)
        msg = str(cm.exception)
        for needle in ("need", "available", "missing", "cgroup", "no disk fallback"):
            self.assertIn(needle, msg)

    def test_pool_is_min_not_sum(self):
        # MemAvailable huge, cgroup 18 GiB: budget must come from cgroup alone
        self._patch_host(1000 * GIB, (18 * GIB, 0), (100 * GIB, 100 * GIB))
        parts = mr.check_memory(1 * GIB, reserve_gib=0)
        self.assertEqual(parts["pool"], "cgroup")
        self.assertEqual(parts["pool_available"], 18 * GIB)

    def test_unlimited_cgroup_falls_back_to_meminfo(self):
        self._patch_host(40 * GIB, (None, None), (100 * GIB, 100 * GIB))
        parts = mr.check_memory(1 * GIB, reserve_gib=0)
        self.assertEqual(parts["pool"], "MemAvailable")
        self.assertEqual(parts["pool_available"], 40 * GIB)

    def test_reserve_boundary(self):
        # need = weights + 2+4+8 GiB margins; budget = avail - reserve
        need = 2 * GIB + 14 * GIB
        self._patch_host(30 * GIB + need, (None, None), (100 * GIB, 100 * GIB))
        mr.check_memory(2 * GIB)  # exactly fits: passes
        self._patch_host(30 * GIB + need - 1, (None, None),
                         (100 * GIB, 100 * GIB))
        with self.assertRaises(mr.RemoteError):
            mr.check_memory(2 * GIB)

    def test_shm_shortage_stops(self):
        self._patch_host(1000 * GIB, (None, None), (100 * GIB, 1 * GIB))
        with self.assertRaises(mr.RemoteError) as cm:
            mr.check_memory(1 * GIB)  # generated margin (4 GiB) > shm free
        self.assertIn("tmpfs", str(cm.exception))

    def test_real_host_passes_for_inkling(self):
        # Real-host smoke: the 16.4 GiB profile must fit (cgroup 100 GiB here).
        parts = mr.check_memory(17629759680)
        self.assertGreater(parts["budget"], 17629759680)


# --------------------------------------------------------------------------- #
# 8. memfd creation and reading
# --------------------------------------------------------------------------- #

class TestMemfd(unittest.TestCase):
    def test_create_write_read(self):
        fd = mr._memfd_create("t8-memfd")
        self.addCleanup(os.close, fd)
        os.ftruncate(fd, 4096)
        payload = os.urandom(4096)
        mr._pwrite_all(fd, payload, 0)
        self.assertEqual(os.pread(fd, 4096, 0), payload)
        self.assertEqual(os.fstat(fd).st_size, 4096)
        target = os.readlink(f"/proc/self/fd/{fd}")
        # some kernels prefix the memfd name with "/"
        self.assertTrue(target.startswith(("memfd:", "/memfd:")), target)

    def test_pwrite_all_handles_short_writes(self):
        fd = mr._memfd_create("t8-short")
        self.addCleanup(os.close, fd)
        os.ftruncate(fd, 4096)
        payload = os.urandom(4096)
        real = os.pwrite
        calls = {"n": 0}

        def flaky(f, buf, off):
            calls["n"] += 1
            if calls["n"] == 1:
                return real(f, bytes(buf[:5]), off)  # short write
            return real(f, buf, off)

        os.pwrite = flaky
        try:
            mr._pwrite_all(fd, payload, 0)
        finally:
            os.pwrite = real
        self.assertEqual(os.pread(fd, 4096, 0), payload)

    def test_sha256_fd(self):
        fd = _memfd_with(DATA)
        self.addCleanup(os.close, fd)
        self.assertEqual(mr._sha256_fd(fd, len(DATA)), SHA)

    def test_file_info_feeds_fetch(self):
        # the spec produced by file_info + token must satisfy fetch_file
        with MockHF(DATA, SHA) as mock, _Patch(mr, "HF_BASE", mock.hf_base):
            entry = {"repo": "owner/repo", "revision": REV_A,
                     "path": "dir/weights.gguf", "size": len(DATA),
                     "sha256": None}
            spec = dict(mr.file_info(entry, TOKEN), token=TOKEN)
            fd, sha = mr.fetch_file(spec, workers=2, chunk=1024 * 1024)
            self.addCleanup(os.close, fd)
            self.assertEqual(sha, SHA)
            self.assertEqual(_read_fd(fd, len(DATA)), DATA)


# --------------------------------------------------------------------------- #
# 9. symlink read from another process
# --------------------------------------------------------------------------- #

class TestSymlinkCrossProcess(unittest.TestCase):
    def test_other_process_reads_memfd_via_symlink(self):
        fd = _memfd_with(DATA)
        self.addCleanup(os.close, fd)
        d = SCRATCH_ROOT / "symlink"
        d.mkdir(parents=True, exist_ok=True)
        link = d / "weights.gguf"
        os.symlink(f"/proc/{os.getpid()}/fd/{fd}", link)
        self.addCleanup(link.unlink, missing_ok=True)
        out = subprocess.run(
            [sys.executable, "-c",
             "import hashlib,sys;"
             "print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())",
             str(link)],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), SHA)


# --------------------------------------------------------------------------- #
# 5./6./7. chunked Range download, retries, sha256
# --------------------------------------------------------------------------- #

class TestDownload(unittest.TestCase):
    def setUp(self):
        self.mock = MockHF(DATA, SHA)
        self.addCleanup(self.mock.close)
        self.spec = {"url": self.mock.resolve_url(), "token": None,
                     "path": "dir/weights.gguf", "size": len(DATA),
                     "sha256": SHA}

    def _state(self):
        return {"done": 0, "lock": threading.Lock(), "total": len(DATA),
                "t0": time.monotonic(), "final_url": None}

    def _fd(self, name, size):
        fd = mr._memfd_create(name)
        self.addCleanup(os.close, fd)
        os.ftruncate(fd, size)
        return fd

    def test_fetch_file_multichunk(self):
        fd, sha = mr.fetch_file(self.spec, workers=3, chunk=1024 * 1024)
        self.addCleanup(os.close, fd)
        self.assertEqual(sha, SHA)
        self.assertEqual(_read_fd(fd, len(DATA)), DATA)
        target = os.readlink(f"/proc/self/fd/{fd}")
        self.assertTrue(target.startswith(("memfd:", "/memfd:")), target)
        self.assertEqual(len(self.mock.cdn_gets), 8)  # 8 MiB / 1 MiB chunks

    def test_fetch_range_exact_bytes(self):
        fd = self._fd("t8-range", len(DATA))
        mr.fetch_range(self.spec, 2 * 1024 * 1024, 3 * 1024 * 1024 + 12345,
                       fd, self._state())
        got = os.pread(fd, 1024 * 1024 + 12346, 2 * 1024 * 1024)
        self.assertEqual(got, DATA[2 * 1024 * 1024:3 * 1024 * 1024 + 12346])

    def test_200_ignored_range_is_fatal(self):
        fd = self._fd("t8-f200", len(DATA))
        self.mock.cdn_plan[self.mock.cdn_path()] = ["200"]
        with self.assertRaises(mr._FatalHTTP):
            mr.fetch_range(self.spec, 0, len(DATA) - 1, fd, self._state())
        self.assertEqual(len(self.mock.cdn_gets), 1)  # no retries

    def test_404_is_fatal(self):
        fd = self._fd("t8-f404", len(DATA))
        self.mock.cdn_plan[self.mock.cdn_path()] = ["404"]
        with self.assertRaises(mr._FatalHTTP):
            mr.fetch_range(self.spec, 0, len(DATA) - 1, fd, self._state())
        self.assertEqual(len(self.mock.cdn_gets), 1)

    def test_403_re_resolves_then_succeeds(self):
        fd = self._fd("t8-f403", len(DATA))
        self.mock.cdn_plan[self.mock.cdn_path()] = ["403", "403"]
        mr.fetch_range(self.spec, 0, len(DATA) - 1, fd, self._state())
        self.assertEqual(_read_fd(fd, len(DATA)), DATA)
        self.assertEqual(len([k for k, _p, _a in self.mock.hf_log
                              if k == "resolve"]), 3)
        self.assertEqual(len(self.mock.cdn_gets), 3)

    def test_429_waits_retry_after(self):
        fd = self._fd("t8-f429", 1024 * 1024)
        self.mock.cdn_plan[self.mock.cdn_path()] = ["429"]
        t0 = time.monotonic()
        mr.fetch_range(self.spec, 0, 1024 * 1024 - 1, fd, self._state())
        self.assertGreaterEqual(time.monotonic() - t0, 0.2)
        self.assertEqual(len(self.mock.cdn_gets), 2)

    def test_503_retries(self):
        fd = self._fd("t8-f503", 1024 * 1024)
        self.mock.cdn_plan[self.mock.cdn_path()] = ["503", "503"]
        mr.fetch_range(self.spec, 0, 1024 * 1024 - 1, fd, self._state())
        self.assertEqual(len(self.mock.cdn_gets), 3)

    def test_dropped_connection_exhausts_retries(self):
        fd = self._fd("t8-reset", len(DATA))
        self.mock.cdn_plan[self.mock.cdn_path()] = ["reset"] * 5
        state = self._state()
        with self.assertRaises(mr.RemoteError) as cm:
            mr.fetch_range(self.spec, 0, len(DATA) - 1, fd, state)
        self.assertIn("5 attempts", str(cm.exception))
        self.assertEqual(len(self.mock.cdn_gets), 5)
        self.assertEqual(state["done"], 0)  # partial bytes rolled back

    def test_dropped_connection_retries_successfully(self):
        fd = self._fd("t8-reset-ok", len(DATA))
        self.mock.cdn_plan[self.mock.cdn_path()] = ["reset"]
        mr.fetch_range(self.spec, 0, len(DATA) - 1, fd, self._state())
        self.assertEqual(_read_fd(fd, len(DATA)), DATA)

    def test_bad_content_range_exhausts_retries(self):
        fd = self._fd("t8-badcr", 1024 * 1024)
        self.mock.cdn_plan[self.mock.cdn_path()] = ["badrange"] * 5
        with self.assertRaises(mr.RemoteError):
            mr.fetch_range(self.spec, 0, 1024 * 1024 - 1, fd, self._state())

    def test_sha_mismatch_redownloads_once_then_stops(self):
        spec = dict(self.spec, sha256=WRONG_SHA)
        with self.assertRaises(mr.RemoteError) as cm:
            mr.fetch_file(spec)
        self.assertIn("re-download", str(cm.exception))
        self.assertEqual(len(self.mock.cdn_gets), 2)  # one full retry

    def test_missing_sha_refused(self):
        with self.assertRaises(mr.RemoteError) as cm:
            mr.fetch_file(dict(self.spec, sha256=None))
        self.assertIn("refusing", str(cm.exception))
        self.assertEqual(len(self.mock.cdn_gets), 0)

    def test_stop_event_aborts_before_any_request(self):
        fd = self._fd("t8-stop", 1024 * 1024)
        stop = threading.Event()
        stop.set()
        with self.assertRaises(mr.RemoteError) as cm:
            mr.fetch_range(self.spec, 0, 1024 * 1024 - 1, fd, self._state(),
                           stop_event=stop)
        self.assertIn("interrupted", str(cm.exception))
        self.assertEqual(len(self.mock.cdn_gets), 0)

    def test_token_stays_off_cdn_during_download(self):
        fd, sha = mr.fetch_file(dict(self.spec, token=TOKEN), workers=2,
                                chunk=1024 * 1024)
        self.addCleanup(os.close, fd)
        self.assertEqual(sha, SHA)
        resolves = [a for k, _p, a in self.mock.hf_log if k == "resolve"]
        # concurrent chunks may each resolve once, but every resolve must
        # carry the token to the HF origin only
        self.assertTrue(resolves)
        self.assertTrue(all(a == "Bearer " + TOKEN for a in resolves))
        self.assertTrue(all(a is None for _p, _a, _r in self.mock.cdn_gets))


# --------------------------------------------------------------------------- #
# 11./12. link_dir: conflict, stale cleanup, isolation, failure cleanup
# --------------------------------------------------------------------------- #

class TestLinkDir(unittest.TestCase):
    def setUp(self):
        self.links = SCRATCH_ROOT / f"links-{id(self)}"
        patch = _Patch(mr, "LINK_ROOT", self.links)
        patch.__enter__()
        self.addCleanup(patch.__exit__, None, None, None)
        self.profile = "t8-selftest-link"

    def _spec(self, path="dir/weights.gguf"):
        return {"path": path, "size": len(DATA), "sha256": SHA,
                "url": "unused", "token": None}

    def test_link_created_and_readable(self):
        fd = _memfd_with(DATA)
        self.addCleanup(os.close, fd)
        d = mr.link_dir(self.profile, [self._spec()], [fd])
        link = d / "weights.gguf"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), f"/proc/{os.getpid()}/fd/{fd}")
        with open(link, "rb") as fh:
            self.assertEqual(fh.read(), DATA)

    def test_second_instance_refused(self):
        fd = _memfd_with(DATA)
        self.addCleanup(os.close, fd)
        d = mr.link_dir(self.profile, [self._spec()], [fd])
        with self.assertRaises(mr.RemoteError) as cm:
            mr.link_dir(self.profile, [self._spec()], [fd])
        self.assertIn("instance already running", str(cm.exception))
        self.assertTrue((d / "weights.gguf").is_symlink())
        with open(d / "weights.gguf", "rb") as fh:
            self.assertEqual(fh.read(len(DATA)), DATA)

    def test_stale_instance_cleaned(self):
        d = self.links / self.profile
        d.mkdir(parents=True)
        os.symlink("/proc/999999999/fd/3", d / "weights.gguf")  # dead target
        fd = _memfd_with(DATA)
        self.addCleanup(os.close, fd)
        d2 = mr.link_dir(self.profile, [self._spec()], [fd])
        self.assertEqual(d2, d)
        self.assertEqual(os.readlink(d2 / "weights.gguf"),
                         f"/proc/{os.getpid()}/fd/{fd}")

    def test_other_profiles_isolated(self):
        fd_a = _memfd_with(DATA[:4096])
        fd_b = _memfd_with(DATA[:4096])
        self.addCleanup(os.close, fd_a)
        self.addCleanup(os.close, fd_b)
        da = mr.link_dir("t8-selftest-a", [self._spec()], [fd_a])
        db = mr.link_dir("t8-selftest-b", [self._spec("dir/other.gguf")], [fd_b])
        os.unlink(da / "weights.gguf")  # make A stale via dead target
        os.symlink("/proc/999999999/fd/3", da / "weights.gguf")
        fd_c = _memfd_with(DATA[:4096])
        self.addCleanup(os.close, fd_c)
        mr.link_dir("t8-selftest-a", [self._spec()], [fd_c])
        # B must be untouched and still readable
        self.assertTrue((db / "other.gguf").is_symlink())
        with open(db / "other.gguf", "rb") as fh:
            self.assertEqual(fh.read(), DATA[:4096])

    def test_bad_fd_cleanup_on_error(self):
        fake_fd = 900000 + os.getpid() % 100000  # never opened
        with self.assertRaises(mr.RemoteError) as cm:
            mr.link_dir(self.profile, [self._spec()], [fake_fd])
        self.assertIn("link_dir failed", str(cm.exception))
        self.assertFalse((self.links / self.profile).exists())

    def test_unlink_dir_idempotent(self):
        fd = _memfd_with(DATA[:1024])
        self.addCleanup(os.close, fd)
        d = mr.link_dir(self.profile, [self._spec()], [fd])
        mr.unlink_dir(d)
        mr.unlink_dir(d)  # tolerates missing
        self.assertFalse(d.exists())


# --------------------------------------------------------------------------- #
# 13. signal handling (in-process)
# --------------------------------------------------------------------------- #

class TestSignalsInProcess(unittest.TestCase):
    def test_sigint_and_sigterm_set_stop(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            sigstate = mr._SignalState()
            prev = mr.install_signal_handlers(sigstate)
            try:
                os.kill(os.getpid(), sig)
                t0 = time.monotonic()
                mr.hold_until_signal(sigstate.stop)
                self.assertLess(time.monotonic() - t0, 5.0)
                self.assertEqual(sigstate.signum, sig)
                self.assertTrue(sigstate.stop.is_set())
            finally:
                mr.restore_signal_handlers(prev)


# --------------------------------------------------------------------------- #
# T6/T7 command builders and installer runner
# --------------------------------------------------------------------------- #

class TestInstallServe(unittest.TestCase):
    PROFILE = {"setup_model": "some-model", "dir_flag": "--model-dir",
               "config": "maya-some-model.json",
               "setup_args": ["--context", "32768", "--no-vision",
                              "--drafting", "off", "--ablation", "off"],
               "files": [{"repo": "o/r", "revision": REV_A,
                          "path": "dir/w.gguf", "size": 1, "sha256": None}]}

    def test_install_command_built_from_json(self):
        with _Patch(mr, "MAYA_SH", Path("/opt/fake/maya.sh")):
            cmd = mr.install_command(self.PROFILE, "prof-name")
        self.assertIsInstance(cmd, list)  # for subprocess, no shell
        self.assertEqual(cmd[0], "/opt/fake/maya.sh")
        self.assertEqual(cmd[1:4], ["--setup", "--model", "some-model"])
        i = cmd.index("--model-dir")
        self.assertEqual(cmd[i + 1], "/dev/shm/maya-remote/prof-name")
        for flag in ("--context", "32768", "--no-vision", "--drafting", "off",
                     "--ablation", "off", "--no-start", "--yes"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[-2:], ["--no-start", "--yes"])

    def test_custom_dir_flag_used(self):
        profile = dict(self.PROFILE, dir_flag="--weights-dir")
        with _Patch(mr, "MAYA_SH", Path("/opt/fake/maya.sh")):
            cmd = mr.install_command(profile, "prof")
        self.assertIn("--weights-dir", cmd)

    def test_serve_command_built_from_json(self):
        with _Patch(mr, "MAYA_SH", Path("/opt/fake/maya.sh")):
            cmd = mr.serve_command(self.PROFILE, 9090)
        self.assertEqual(cmd, ["/opt/fake/maya.sh", "--config",
                               "maya-some-model.json", "--port", "9090"])

    def test_run_install_success_streams_to_log(self):
        log = SCRATCH_ROOT / f"install-{id(self)}.log"
        suspects = mr.run_install(["/bin/echo", "fake downloading weights"], log)
        self.assertEqual(suspects, ["fake downloading weights"])
        self.assertIn("fake downloading weights", log.read_text())

    def test_run_install_failure_raises(self):
        log = SCRATCH_ROOT / f"install-fail-{id(self)}.log"
        with self.assertRaises(mr.RemoteError) as cm:
            mr.run_install(["/bin/false"], log)
        self.assertIn("exit code", str(cm.exception))
        self.assertTrue(log.exists())


# --------------------------------------------------------------------------- #
# end-to-end launcher subprocess tests (fake maya.sh + mock HF, env hooks)
# --------------------------------------------------------------------------- #

FAKE_MAYA_SH = r"""#!/bin/sh
case "$*" in
  *--setup*)
    echo "fake-setup: args: $*"
    echo "fake-setup: complete"
    exit "${FAKE_SETUP_EXIT:-0}" ;;
  *--config*)
    echo "fake-serve: args: $*"
    touch "$READY_FILE"
    trap 'exit 42' TERM
    trap 'exit 43' INT
    while :; do sleep 0.2; done ;;
  *)
    echo "fake: unknown args: $*" >&2
    exit 9 ;;
esac
"""


class TestLauncherSubprocess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prof = f"t8-e2e-{os.getpid()}"
        cls.mock = MockHF(DATA, SHA)
        cls.cfg = _write_json(SCRATCH_ROOT / "e2e-config.json", {cls.prof: {
            "setup_model": cls.prof,
            "dir_flag": "--model-dir",
            "config": f"maya-{cls.prof}.json",
            "setup_args": ["--context", "32768"],
            "files": [{"repo": "owner/repo", "revision": REV_A,
                       "path": "dir/weights.gguf", "size": len(DATA),
                       "sha256": SHA}]}})
        cls.fake_sh = SCRATCH_ROOT / "fake-maya.sh"
        cls.fake_sh.write_text(FAKE_MAYA_SH)
        cls.fake_sh.chmod(0o755)
        cls.ready = SCRATCH_ROOT / "e2e-ready.flag"

    @classmethod
    def tearDownClass(cls):
        cls.mock.close()
        for path in (mr.LINK_ROOT / cls.prof,
                     mr.LINK_ROOT / f"install-{cls.prof}.log"):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            elif path.exists():
                path.unlink()

    def setUp(self):
        self.ready.unlink(missing_ok=True)
        self._drop()

    def tearDown(self):
        self._drop()
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.communicate()

    def _drop(self):
        d = mr.LINK_ROOT / self.prof
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    def _launch(self, drop_token=False, extra=None):
        env = dict(os.environ)
        env["MAYA_REMOTE_CONFIG"] = str(self.cfg)
        env["MAYA_REMOTE_HF_BASE"] = self.mock.hf_base
        env["MAYA_REMOTE_MAYA_SH"] = str(self.fake_sh)
        env["READY_FILE"] = str(self.ready)
        env["HF_TOKEN"] = TOKEN
        if drop_token:
            env.pop("HF_TOKEN", None)
        if extra:
            env.update(extra)
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(mr.__file__)), self.prof],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        return self._proc

    def _wait_ready(self, proc, timeout=120):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.ready.exists():
                return
            if proc.poll() is not None:
                _out, err = proc.communicate()
                self.fail(f"launcher exited early rc={proc.returncode}\n"
                          f"stderr: {err.decode()[-3000:]}")
            time.sleep(0.2)
        proc.kill()
        proc.communicate()
        self.fail("launcher never became ready")

    def _wait_gone(self, path, timeout=15):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not os.path.lexists(path):
                return
            time.sleep(0.2)
        self.fail(f"{path} still present after exit")

    def test_dry_run_needs_no_token_and_downloads_nothing(self):
        gets_before = len(self.mock.cdn_gets)
        env = dict(os.environ)
        env["MAYA_REMOTE_CONFIG"] = str(self.cfg)
        env["MAYA_REMOTE_HF_BASE"] = self.mock.hf_base
        env.pop("HF_TOKEN", None)
        out = subprocess.run(
            [sys.executable, str(Path(mr.__file__)), self.prof, "--dry-run"],
            env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("dir/weights.gguf", out.stdout)
        self.assertIn(str(len(DATA)), out.stdout)
        self.assertIn(SHA[:16], out.stdout)
        self.assertIn("--setup", out.stdout)
        self.assertIn("--port 8080", out.stdout)
        self.assertEqual(len(self.mock.cdn_gets) - gets_before, 0)
        self.assertFalse((mr.LINK_ROOT / self.prof).exists())

    def test_sigterm_full_flow_and_cleanup(self):
        gets_before = len(self.mock.cdn_gets)
        proc = self._launch()
        self._wait_ready(proc)
        link = mr.LINK_ROOT / self.prof / "weights.gguf"
        self.assertTrue(link.is_symlink())
        self.assertTrue(os.readlink(link).startswith(f"/proc/{proc.pid}/fd/"))
        digest = hashlib.sha256()
        with open(link, "rb") as fh:  # read model through the symlink
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        self.assertEqual(digest.hexdigest(), SHA)
        fds = os.listdir(f"/proc/{proc.pid}/fd")  # launcher holds memfds
        self.assertTrue(any(os.readlink(f"/proc/{proc.pid}/fd/{f}")
                            .startswith("memfd:") for f in fds))
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 42)  # Maya's actual exit status
        self._wait_gone(mr.LINK_ROOT / self.prof)
        text = out.decode() + err.decode()
        self.assertNotIn(TOKEN, text)          # token never leaks
        self.assertTrue(all(a is None
                            for _p, _a, _r in self.mock.cdn_gets[gets_before:]))
        log = mr.LINK_ROOT / f"install-{self.prof}.log"  # log stays in tmpfs
        self.assertTrue(log.exists())
        log_text = log.read_text()
        self.assertIn("fake-setup", log_text)
        self.assertNotIn(TOKEN, log_text)

    def test_sigint_full_flow_and_cleanup(self):
        proc = self._launch()
        self._wait_ready(proc)
        os.kill(proc.pid, signal.SIGINT)
        _out, _err = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 43)
        self._wait_gone(mr.LINK_ROOT / self.prof)

    def test_install_failure_cleans_everything(self):
        proc = self._launch(extra={"FAKE_SETUP_EXIT": "3"})
        _out, err = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("installer failed", err.decode())
        self.assertFalse((mr.LINK_ROOT / self.prof).exists())

    def test_second_instance_refused(self):
        p1 = self._launch()
        self._wait_ready(p1)
        p2 = self._launch()
        _out2, err2 = p2.communicate(timeout=180)
        self.assertEqual(p2.returncode, 1)
        self.assertIn("instance already running", err2.decode())
        self.assertIsNone(p1.poll())  # first instance unaffected
        self.assertTrue((mr.LINK_ROOT / self.prof / "weights.gguf").is_symlink())
        os.kill(p1.pid, signal.SIGTERM)
        p1.communicate(timeout=120)
        self.assertEqual(p1.returncode, 42)
        self._wait_gone(mr.LINK_ROOT / self.prof)


if __name__ == "__main__":
    unittest.main(verbosity=2)
