"""The sandbox's side of a weight-space session: a persistent Python kernel
that runs the language model's code over the weights.

Started by ``sandbox.Sandbox`` as ``python3 -I sandbox_kernel.py WORKDIR
NN_DIR``, in WORKDIR, with no network, in its own process namespace, as
the user ``nobody``. It sees the weights (``W``, numpy arrays), the
architecture (``SPEC``) and the tools; test runs and probes are asked of the
parent, which holds the pages, and come back as numbers.

An audit hook, installed once numpy is loaded and before any cell runs,
refuses sockets, new processes and threads, native calls, links, opening
folders, and any file outside WORKDIR and the Python library folders; and
the ways a cell could reach the hook itself: the garbage collector's object
lists, frames (``sys._getframe``, a traceback's or a generator's frame,
signal handlers), tracing and profiling, other interpreters, new audit
hooks. Everything the hook decides by is bound inside it when it is made:
tuples and strings, and the C functions it calls (``os.lstat``,
``os.readlink``, ``os.getcwd``), never a module global or a Python-level
function a cell could replace; and nothing a cell can reach refers to it.

The hook is the second layer, not the boundary: numpy can read and write
the process's own memory, so code determined to can get past anything in
the process. The boundary is the operating system's: the user ``nobody``,
who can't read the pages' folders (owner-only); no network; and a parent
that trusts nothing this process writes.

Protocol (JSON lines): the parent sends {"op": "exec", "code": ...,
"nonce": ...}; the kernel answers {"op": "rpc", "id": ..., "fn": ...,
"args": ..., "file": ...} for each tool call (the parent replies {"id": ...,
"ok": ..., "result" | "error": ...}), then {"op": "done", "nonce": ...,
"out": ..., "error": ..., "w_ok": ...}. The nonce is new for every cell and kept where a cell can't
see it, so a cell can't end itself early with a "done" of its own.
"""

import contextlib
import io
import json
import os
import sys

WORK = os.path.realpath(sys.argv[1])
NN = os.path.realpath(sys.argv[2])
sys.path.insert(0, NN)
os.chdir(WORK)

import numpy as np  # noqa: E402

from rfpii_nn import stem, wsp  # noqa: E402

sys.path.remove(NN)  # the rest of nn/ (datasets among it) is not the kernel's

import _json  # noqa: E402  (the C scanner: the kernel reads the parent through nothing a cell can replace)
import gc  # noqa: E402
import types  # noqa: E402

PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
PROTO_IN = os.fdopen(os.dup(0), "r", buffering=1)
# anything written to the real stdout/stderr goes to a file, not the protocol
_sink = os.open(os.path.join(WORK, "kernel.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
os.dup2(_sink, 1)
os.dup2(_sink, 2)
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)

OUT_LIMIT = 6000


def _rpc(fn, args=None, weights=None):
    _rpc.n += 1
    msg = {"op": "rpc", "id": _rpc.n, "fn": fn, "args": args or {}}
    if weights is not None:
        f = f"rpc_{_rpc.n:04d}.npz"
        np.savez(os.path.join(WORK, f), **stem.clean(weights))
        msg["file"] = f
    PROTO_OUT.write(json.dumps(msg) + "\n")
    PROTO_OUT.flush()
    while True:  # the reply to this call (not one to a call a cell wrote itself)
        line = PROTO_IN.readline()
        if not line:
            raise SystemExit("the session ended")
        r = json.loads(line)
        if isinstance(r, dict) and r.get("id") == msg["id"]:
            break
    if not r.get("ok"):
        raise RuntimeError(r.get("error", "refused"))
    return r.get("result")


_rpc.n = 0


def try_run(weights, note=""):
    """One test run (counted against the budget): the candidate is scored, on a
    copy, against the pipeline's masks on the training pages. Returns each
    output's IoU, recall, precision and agreement, whether the test passes
    (every output's IoU at its threshold or above), IoU by group of pages,
    and the runs left."""
    return _rpc("try", {"note": str(note)}, weights)


def probe(weights, pages, channels, where=None):
    """Statistics of activations on chosen training pages (not counted): per
    page and channel, quantiles, mean and the share above 0.5; the outputs'
    counts (tp, fp, fn, tn) against the pipeline; with where="fn:stamp" (tp,
    fp, fn, tn, pipe, nopipe, stem, nostem, then an output), the same
    statistics over just those pixels, when there are enough of them. Never
    a pixel's value or position."""
    return _rpc("probe", {"pages": list(map(int, pages)), "channels": list(channels), "where": where}, weights)


def submit(weights, reasons):
    """Hand in a stem as the session's answer, with your reasons. The last one
    submitted is the answer."""
    return _rpc("submit", {"reasons": str(reasons)}, weights)


def budget():
    """Test runs left."""
    return _rpc("budget")


def forward(weights, rgb, keep=None):
    """Run a stem on an image you make yourself (H, W, 3), 0-255: returns
    {channel: (H, W)} for the outputs and the channels named in keep ("all"
    for every one). The numpy reference: slow on big images."""
    return stem.forward_numpy(weights, rgb, keep)


def show(weights, layers=None):
    """The printer: the weights as text (layers: a list of names, or all)."""
    return wsp.text(weights, layers)


def diff(a, b):
    """Which weights two stems differ in, and by how much."""
    return wsp.diff(a, b)


def blank():
    """A stem with every weight 0."""
    return stem.zeros()


G = {"__name__": "__session__", "np": np, "SPEC": wsp.spec(), "CHANNELS": stem.channels(), "OUTPUTS": list(stem.OUTPUTS),
     "try_run": try_run, "probe": probe, "submit": submit, "budget": budget, "forward": forward, "show": show,
     "diff": diff, "blank": blank}
with np.load(os.path.join(WORK, "start.npz"), allow_pickle=False) as z:
    G["W"] = {k: z[k].astype(np.float32) for k in z.files}


def _read_roots():
    """The folders a cell may read: Python's library folders, the kernel's own
    package and its work folder (not the rest of nn/, nor / or /usr)."""
    def under(p, roots):
        return any(p == r or p.startswith(r.rstrip("/") + "/") for r in roots)

    roots = {os.path.realpath(p) for p in sys.path if p and os.path.isdir(p) and not under(os.path.realpath(p), [NN])}
    roots |= {os.path.join(NN, "rfpii_nn"), WORK, "/dev/null", os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)}
    return tuple(sorted(r for r in roots if r not in ("/", "/usr", "/usr/local")))


def _guard(work, read_roots):
    """Install the audit hook (once, before any cell). Returns ``walk``, the
    only way to read a traceback's frames, for the kernel to show a cell's
    error. Neither is kept anywhere a cell can reach."""
    blocked = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
               "ctypes.", "os.kill", "os.killpg", "pty.", "winreg", "webbrowser", "urllib.Request", "http.client", "ftplib",
               "smtplib", "imaplib", "poplib", "nntplib", "telnetlib", "os.link", "os.symlink", "mmap.",
               "_thread.start", "sys._getframe", "sys._current_frames", "sys._current_exceptions", "sys.settrace",
               "sys.setprofile", "sys.monitoring", "sys.addaudithook", "sys.remote_exec", "gc.get_",
               "cpython.PyInterpreterState_New", "resource.setrlimit", "resource.prlimit", "signal.")
    path_events = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate", "os.utime",
                   "shutil.", "os.listdir", "os.scandir", "glob.glob", "os.chdir", "os.chflags", "os.lchown", "os.lchmod",
                   "os.setxattr", "os.removexattr", "os.listxattr", "os.getxattr")
    listing = ("os.listdir", "os.scandir", "glob.glob", "glob.glob/2")
    no_import = ("signal", "_signal", "_posixsubprocess", "subprocess", "multiprocessing", "_multiprocessing", "socket",
                 "_socket", "ssl", "_ssl", "_interpreters", "_xxsubinterpreters", "_interpqueues", "_interpchannels",
                 "_xxinterpchannels", "concurrent", "_testcapi", "_testinternalcapi", "_testmultiphase",
                 "_testsinglephase", "_testbuffer", "_testimportmultiple", "_testlimitedcapi", "_ctypes_test",
                 "faulthandler", "pdb", "bdb")
    frame_attrs = ("tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_back")
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    kernel = [False]  # True only inside walk(), for the kernel's own traceback

    def real(path, _lstat=os.lstat, _readlink=os.readlink, _getcwd=os.getcwd, _OSError=OSError, _PE=PermissionError):
        # os.path.realpath, by lstat and readlink alone (C functions bound here)
        if not path.startswith("/"):
            path = _getcwd() + "/" + path
        todo = path.split("/")[::-1]
        done = ""
        hops = 0
        while todo:
            name = todo.pop()
            if name == "" or name == ".":
                continue
            if name == "..":
                done = done[:done.rfind("/")] if done else ""
                continue
            nxt = done + "/" + name
            try:
                st = _lstat(nxt)
            except _OSError:
                done = nxt  # not there (yet), or not ours to look at: the operation itself will say
                continue
            if (st.st_mode & 0o170000) == 0o120000:
                hops += 1
                if hops > 40:
                    raise _PE("sandbox: too many links")
                target = _readlink(nxt)
                if target.startswith("/"):
                    done = ""
                todo.extend(target.split("/")[::-1])
                continue
            done = nxt
        return done or "/"

    def under(p, roots):
        for r in roots:
            if p == r or p.startswith(r + "/"):
                return True
        return False

    def hook(event, args, _real=real, _under=under, _work=(work,), _read=tuple(read_roots),
             _list=(work,) + tuple(read_roots), _blocked=blocked, _paths=path_events, _listing=listing,
             _no_import=no_import, _frame_attrs=frame_attrs, _wf=write_flags, _kernel=kernel, _type=type, _str=str,
             _bytes=bytes, _int=int, _none=type(None), _float=float, _tuple=tuple, _bool=bool, _lstat=os.lstat,
             _OSError=OSError, _PE=PermissionError, _enc=sys.getfilesystemencoding()):
        if _type(event) is not _str:
            return  # only sys.audit() from a cell names an event so; Python's own are plain strings
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            t = _type(path)
            if t is _int:
                return  # a descriptor it already has
            if t is _bytes:
                path = path.decode(_enc, "surrogateescape")
            elif t is not _str:
                raise _PE("sandbox: open a path given as a string")
            if mode is not None and _type(mode) is not _str:
                raise _PE("sandbox: odd open mode")
            p = _real(path)
            write = (mode is not None and ("w" in mode or "a" in mode or "x" in mode or "+" in mode)) or \
                (_type(flags) is _int and (flags & _wf) != 0)
            if write and not _under(p, _work):
                raise _PE(f"sandbox: no writing outside the work folder ({p})")
            if not write and not _under(p, _read):
                raise _PE(f"sandbox: no reading outside the work folder ({p})")
            try:
                st = _lstat(p)
            except _OSError:
                return
            if (st.st_mode & 0o170000) == 0o040000:
                raise _PE(f"sandbox: no opening folders ({p})")
            return
        if event == "object.__getattr__":
            if _type(args[1]) is _str and args[1] in _frame_attrs and not _kernel[0]:
                raise _PE("sandbox: frames are not allowed")
            return
        if event == "import":
            name = args[0]
            if _type(name) is _str and (name in _no_import or name.split(".")[0] in _no_import):
                raise _PE(f"sandbox: import {name} is not allowed")
            return
        if event.startswith(_blocked):
            raise _PE(f"sandbox: {event} is not allowed")
        if event.startswith(_paths):
            roots = _list if event in _listing else _work
            first = True
            for a in args:
                t = _type(a)
                if t is _str or t is _bytes:
                    if not _under(_real(a.decode(_enc, "surrogateescape") if t is _bytes else a), roots):
                        raise _PE(f"sandbox: {event} outside the work folder")
                elif first and t is _int:
                    raise _PE(f"sandbox: {event} on a descriptor is not allowed")
                elif not (t is _int or t is _none or t is _float or t is _tuple or t is _bool):
                    raise _PE(f"sandbox: {event}: give paths as strings")
                first = False

    def walk(tb, _kernel=kernel, _TB=types.TracebackType, _type=type, _isenabled=gc.isenabled, _disable=gc.disable,
             _enable=gc.enable):
        """(file, line, function) of each entry of a real traceback, read with
        the collector off and nothing but C attribute reads in between, so
        that no cell code runs while frames can be read."""
        out = []
        if _type(tb) is not _TB:
            return out
        was = _isenabled()
        _disable()
        _kernel[0] = True
        try:
            n = 0
            while tb is not None and n < 64 and _type(tb) is _TB:
                c = tb.tb_frame.f_code
                out.append((c.co_filename, tb.tb_lineno, c.co_name))
                tb = tb.tb_next
                n += 1
        finally:
            _kernel[0] = False
            if was:
                _enable()
        return out

    for m in ("signal", "_signal"):
        sys.modules.pop(m, None)  # signal handlers are handed frames; and its import is refused from now on
    sys.addaudithook(hook)
    return walk


def _clip(s):
    return s if len(s) <= OUT_LIMIT else s[: OUT_LIMIT // 3] + f"\n...[{len(s) - OUT_LIMIT} characters cut]...\n" + s[-2 * OUT_LIMIT // 3:]


def _error_text(e, entries, cell_lines):
    """A cell's error as a traceback: its entries (not the kernel's), with
    the cell's own lines shown, then the exception."""
    lines = ["Traceback (most recent call last):"]
    for f, n, name in entries[-12:]:
        f = "".join([f]) if isinstance(f, str) else "?"
        name = "".join([name]) if isinstance(name, str) else "?"
        if f.endswith("sandbox_kernel.py"):
            continue
        lines.append(f'  File "{f}", line {n}, in {name}')
        if f == "<cell>" and 0 < n <= len(cell_lines):
            lines.append("    " + cell_lines[n - 1].strip())
    try:
        msg = str(e)
    except Exception:
        msg = "?"
    lines.append(f"{type(e).__name__}: {msg}" if msg else type(e).__name__)
    return "\n".join(lines)


def main():
    walk = _guard(WORK, _read_roots())
    # bound now, before any cell can replace them
    scan = _json.make_scanner(json.JSONDecoder())
    readline, write, flush = PROTO_IN.readline, PROTO_OUT.write, PROTO_OUT.flush
    dumps, run, comp, err_text, clip = json.dumps, exec, compile, _error_text, _clip
    tb_of = BaseException.__dict__["__traceback__"].__get__
    _str, _dict, _type = str, dict, type
    while True:
        line = readline()
        if not line:
            break
        try:
            msg = scan(line, 0)[0]
        except Exception:
            continue
        if _type(msg) is not _dict or msg.get("op") != "exec" or _type(msg.get("code")) is not _str \
                or _type(msg.get("nonce")) is not _str:
            continue
        code, nonce = msg["code"], msg["nonce"]
        buf, err = io.StringIO(), None
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                run(comp(code, "<cell>", "exec"), G)
            except SystemExit as e:
                if _str(e) == "the session ended":
                    break
                err = "SystemExit is not allowed in a cell"
            except BaseException as e:  # noqa: BLE001
                entries = walk(tb_of(e))
                try:
                    err = err_text(e, entries, code.splitlines())
                except BaseException:  # noqa: BLE001
                    err = "the cell failed (its error could not be shown)"
        w_ok = None
        try:
            kept = stem.clean(G.get("W", {}))
            np.savez(os.path.join(WORK, "current.npz"), **kept)
            if isinstance(G.get("W"), dict):
                G["W"].update(kept)  # every array back in its layer's shape, in place
            w_ok = True
        except Exception as e:  # W is not a valid stem: keep the last one
            w_ok = f"W is not a valid stem and was not kept: {e}"[:600]
        try:
            out = clip(buf.getvalue())
        except Exception:
            out = ""
        write(dumps({"op": "done", "nonce": nonce, "out": out if _type(out) is _str else "",
                     "error": err if _type(err) is _str else None, "w_ok": w_ok}) + "\n")
        flush()


if __name__ == "__main__":
    main()
