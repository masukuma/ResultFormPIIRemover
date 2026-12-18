"""The parent's side of the sandbox (``sandbox_kernel.py``): starts the
kernel in a folder of its own, isolated, under resource limits and a time
limit per cell, and answers its tool calls (test runs, probes, a submitted
stem) with the handlers it is given. The pages stay in this process.

Isolation, every layer required: ``unshare -n -p -f --kill-child`` (a
network namespace with no interfaces, and a process namespace, so that
nothing the kernel starts outlives it); ``setpriv`` to the user ``nobody``
with no new privileges (who can't read the pages' folders, which are
owner-only); a clean environment (no proxy, no keys); resource limits
(memory, file size, open files); a new folder for every start of the
kernel; and the kernel's audit hook. Without the layers (not root, no
``unshare`` or ``setpriv``) a sandbox is refused, unless
``unsafe_no_isolation=True`` is given, for tests and development on pages
that are not personal data.

The parent trusts nothing the kernel writes: every line is checked
(length, JSON, its fields, the cell's nonce), and a bad one restarts the
kernel; files are read from the kernel's folder by name, relative to the
folder's descriptor, without following links, only if they are plain
files with one name, of the kernel's user, and small; and the parent never
writes into a folder the kernel's user has had.
"""

from __future__ import annotations

import io
import json
import os
import re
import resource
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import stem

NN_DIR = Path(__file__).resolve().parent.parent
KERNEL = Path(__file__).resolve().parent / "sandbox_kernel.py"
NOBODY = 65534
LAYERS = ("netns", "pidns", "nobody")
MAX_LINE = 4 << 20  # bytes in one line from the kernel
MAX_FILE = 8 << 20  # bytes in a weights file from the kernel
NAME = re.compile(r"(?:rpc_\d{4,9}|current)\.npz")


def drop_privileges():
    """The command prefix that runs a program as ``nobody``, with no groups,
    capabilities or new privileges."""
    return ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--inh-caps=-all", "--no-new-privs"]


def namespaces():
    """The command prefix that runs a program with no network, as process 1
    of a namespace of its own (everything in it dies with it)."""
    return ["unshare", "-n", "-p", "-f", "--kill-child"]


def isolation_available():
    """Which isolation layers this machine offers to the sandbox."""
    root = os.geteuid() == 0
    ok = {k: False for k in LAYERS}
    if root and shutil.which("unshare"):
        ok["netns"] = subprocess.run(["unshare", "-n", "true"], capture_output=True).returncode == 0
        ok["pidns"] = subprocess.run(namespaces() + ["true"], capture_output=True).returncode == 0
    if root and shutil.which("setpriv"):
        ok["nobody"] = subprocess.run(drop_privileges() + ["true"], capture_output=True).returncode == 0
    return ok


def _limits(mem_bytes):
    def f():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return f


class SandboxError(RuntimeError):
    pass


class ProtocolError(SandboxError):
    """The kernel wrote something that is not the protocol."""


def _npz_bytes(w):
    buf = io.BytesIO()
    np.savez(buf, **w)
    return buf.getvalue()


class Sandbox:
    """A persistent kernel. ``handlers``: {"try"|"probe"|"submit"|"budget":
    f(args, weights or None) -> JSON-able result}."""

    def __init__(self, start, handlers, timeout=600.0, mem_gb=4.0, rpc_per_cell=60, unsafe_no_isolation=False):
        self.handlers = handlers
        self.timeout = timeout
        self.mem = int(mem_gb * (1 << 30))
        self.rpc_per_cell = rpc_per_cell
        avail = isolation_available()
        missing = [k for k in LAYERS if not avail[k]]
        if missing and not unsafe_no_isolation:
            raise SandboxError(
                f"the sandbox's isolation is not available here ({', '.join(missing)} missing; it needs root, unshare "
                "and setpriv): the language model's code would run unconfined, so no session starts. For tests and "
                "development on pages that are not personal data only, pass unsafe_no_isolation=True "
                "(--unsafe-no-isolation).")
        self.unsafe = bool(missing)
        self.isolation = avail
        self.weights = stem.clean(start)
        # the kernels' folders live in one of root's, which the kernel's user can pass through but not change
        self.base = Path(tempfile.mkdtemp(prefix="rfpii-wsp-", dir="/tmp"))
        os.chmod(self.base, 0o711 if avail["nobody"] else 0o700)
        self.dir = None
        self.dfd = None
        self.proc = None
        self.restarts = 0
        self._buf = b""
        self.nonce = None

    # --- the process --------------------------------------------------------------------

    def _cmd(self):
        cmd = []
        if self.isolation["netns"] and self.isolation["pidns"]:
            cmd += namespaces()
        elif self.isolation["netns"]:
            cmd += ["unshare", "-n"]
        if self.isolation["nobody"]:
            cmd += drop_privileges()
        return cmd + [sys.executable, "-I", str(KERNEL), str(self.dir), str(NN_DIR)]

    def _new_dir(self):
        """A new folder for the kernel, with start.npz in it, written before
        the kernel's user can enter; the last one is removed."""
        old, old_fd = self.dir, self.dfd
        d = Path(tempfile.mkdtemp(prefix="k", dir=self.base))  # 0700, root's
        dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        fd = os.open("start.npz", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=dfd)
        try:
            data = memoryview(_npz_bytes(self.weights))
            while data:
                data = data[os.write(fd, data):]
            if self.isolation["nobody"]:
                os.fchown(fd, NOBODY, NOBODY)
        finally:
            os.close(fd)
        if self.isolation["nobody"]:
            os.fchown(dfd, NOBODY, NOBODY)
        os.fchmod(dfd, 0o700)
        self.dir, self.dfd = d, dfd
        if old_fd is not None:
            os.close(old_fd)
        if old is not None:
            self._remove(old)

    @staticmethod
    def _remove(path):
        if shutil.rmtree.avoids_symlink_attacks:  # removes what is there by descriptor, following no link
            shutil.rmtree(path, ignore_errors=True)

    def start(self):
        self.close()
        self._new_dir()
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.dir), "LANG": "C.UTF-8", "OMP_NUM_THREADS": "2",
               "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
        self.proc = subprocess.Popen(self._cmd(), cwd=self.dir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, preexec_fn=_limits(self.mem), bufsize=0)
        os.set_blocking(self.proc.stdout.fileno(), False)
        os.set_blocking(self.proc.stdin.fileno(), False)
        self._buf = b""

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()
        if self.proc:
            for f in (self.proc.stdin, self.proc.stdout):
                try:
                    f.close()
                except OSError:
                    pass
        self.proc = None

    def cleanup(self):
        self.close()
        if self.dfd is not None:
            os.close(self.dfd)
            self.dfd = None
        self._remove(self.base)

    def _restart(self):
        self.close()
        self.restarts += 1
        self.start()

    # --- talking to it --------------------------------------------------------------------

    def _readline(self, deadline):
        """The kernel's next line, or None at the deadline. Reads what is
        there without waiting for a line's end, so a partial line can't hold
        the parent past the deadline."""
        fd = self.proc.stdout.fileno()
        while True:
            i = self._buf.find(b"\n")
            if i >= 0:
                line, self._buf = self._buf[:i], self._buf[i + 1:]
                return line
            if len(self._buf) > MAX_LINE:
                raise ProtocolError(f"a line of more than {MAX_LINE >> 20} MB")
            left = deadline - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([fd], [], [], min(left, 1.0))
            if r:
                try:
                    chunk = os.read(fd, 1 << 16)
                except BlockingIOError:
                    continue
                if not chunk:  # its end of the pipe is closed: stopped, or about to
                    raise SandboxError(f"the kernel stopped (exit {self.proc.poll()})")
                self._buf += chunk
            elif self.proc.poll() is not None:
                raise SandboxError(f"the kernel stopped (exit {self.proc.returncode})")

    def _send(self, obj, deadline):
        data = memoryview((json.dumps(obj) + "\n").encode())
        fd = self.proc.stdin.fileno()
        while data:
            left = deadline - time.time()
            if left <= 0:
                return False
            _, w, _ = select.select([], [fd], [], min(left, 1.0))
            if w:
                try:
                    data = data[os.write(fd, data):]
                except BlockingIOError:
                    continue
                except BrokenPipeError:
                    raise SandboxError("the kernel stopped")
            elif self.proc.poll() is not None:
                raise SandboxError(f"the kernel stopped (exit {self.proc.returncode})")
        return True

    def _load(self, name):
        """Weights the kernel wrote, by name: opened relative to its folder's
        descriptor, following no link, only a plain file with one name, of
        the kernel's user, and small; read into memory, then parsed."""
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise SandboxError(f"bad weights file {name!r}")
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=self.dfd)
        except OSError as e:
            raise SandboxError(f"bad weights file {name!r}: {e.strerror}") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MAX_FILE or \
                    (self.isolation["nobody"] and st.st_uid != NOBODY):
                raise SandboxError(f"bad weights file {name!r}")
            parts, n = [], 0
            while True:
                b = os.read(fd, 1 << 20)
                if not b:
                    break
                n += len(b)
                if n > MAX_FILE:
                    raise SandboxError(f"bad weights file {name!r}: too big")
                parts.append(b)
        finally:
            os.close(fd)
        try:
            with np.load(io.BytesIO(b"".join(parts)), allow_pickle=False) as z:
                return stem.clean({k: z[k] for k in z.files})
        except Exception as e:  # noqa: BLE001
            raise SandboxError(f"bad weights file {name!r}: {type(e).__name__}") from None

    @staticmethod
    def _text(v, limit):
        return v[:limit] if isinstance(v, str) else None

    def run(self, code):
        """Run a cell. Returns {"out", "error", "w_ok", "seconds", "timed_out", "rpc"}."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        t0 = time.time()
        deadline = t0 + self.timeout
        calls = []

        def stopped(why, timed_out=False):
            self._restart()
            return {"out": "", "error": f"{why}; the kernel was restarted with W as last kept (other variables are lost)",
                    "w_ok": None, "seconds": round(time.time() - t0, 1), "timed_out": timed_out, "rpc": calls}

        self.nonce = secrets.token_hex(16)
        try:
            if not self._send({"op": "exec", "code": code, "nonce": self.nonce}, deadline):
                return stopped(f"the cell ran past {self.timeout:.0f} s and was stopped", True)
        except SandboxError as e:
            return stopped(str(e))
        while True:
            try:
                line = self._readline(deadline)
                if line is None:
                    return stopped(f"the cell ran past {self.timeout:.0f} s and was stopped", True)
                try:
                    msg = json.loads(line)
                except (ValueError, RecursionError):
                    raise ProtocolError("a line that is not JSON") from None
                if not isinstance(msg, dict):
                    raise ProtocolError("a line that is not an object")
                op = msg.get("op")
                if op == "done":
                    if msg.get("nonce") != self.nonce:
                        raise ProtocolError("a 'done' that is not this cell's")
                    kept = msg.get("w_ok")
                    if kept is not True:
                        kept = self._text(kept, 600) or "W was not kept"
                    else:
                        try:
                            self.weights = self._load("current.npz")
                        except SandboxError as e:
                            kept = str(e)
                    return {"out": self._text(msg.get("out"), 8000) or "", "error": self._text(msg.get("error"), 8000),
                            "w_ok": kept, "seconds": round(time.time() - t0, 1), "timed_out": False, "rpc": calls}
                if op != "rpc":
                    raise ProtocolError(f"an unknown message ({str(op)[:40]!r})")
                fn, args, f = msg.get("fn"), msg.get("args") or {}, msg.get("file")
                t1 = time.time()
                try:
                    if len(calls) >= self.rpc_per_cell:
                        raise SandboxError(f"at most {self.rpc_per_cell} tool calls a cell")
                    if not isinstance(fn, str) or fn not in self.handlers:
                        raise SandboxError(f"no tool {str(fn)[:40]!r}")
                    if not isinstance(args, dict):
                        raise SandboxError("a tool's arguments are a dict")
                    w = self._load(f) if f is not None else None
                    res = {"ok": True, "result": self.handlers[fn](args, w)}
                except Exception as e:  # noqa: BLE001  (the tool's refusal goes back to the model's code)
                    res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                rid = msg.get("id")
                res["id"] = rid if isinstance(rid, int) and not isinstance(rid, bool) else None
                logged = args if isinstance(args, dict) and len(json.dumps(args)) <= 4000 else "(not shown)"
                calls.append({"fn": fn if isinstance(fn, str) else None, "args": logged, "ok": res["ok"],
                              "seconds": round(time.time() - t1, 1)})
                deadline += time.time() - t1  # tool time doesn't count against the cell
                if not self._send(res, deadline):
                    return stopped(f"the cell ran past {self.timeout:.0f} s and was stopped", True)
            except ProtocolError as e:
                return stopped(f"the kernel broke the protocol ({e})")
            except SandboxError as e:
                return stopped(str(e))
