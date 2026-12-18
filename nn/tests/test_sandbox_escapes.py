"""The review's proofs of concept against the real sandbox (H6, M9 and the
driver's trust in the kernel), each of which must now fail:

1. a cell edits the audit hook's allow-list through a tool's ``__globals__``
   and reads a file outside its folder;
2. a cell turns the hook's path rule off, replaces ``start.npz`` with a
   symbolic link and exits, so that the root parent writes through the link
   and gives the target to ``nobody``;
3. a cell writes a forged or broken protocol line to the parent.

The isolation tests need root (``unshare``, ``setpriv``) and are skipped
without it; the rest run anywhere, without isolation where there is none.
"""

import json
import os
import stat
import tempfile
import unittest

import numpy as np

from rfpii_nn import inkset, sandbox, stem

from .helpers import TempDir, fake_inkset

ISOLATED = all(sandbox.isolation_available().values())


def make_sandbox(handlers=None, **kw):
    return sandbox.Sandbox(stem.zeros(), handlers or {"budget": lambda a, w: 7}, timeout=20,
                           unsafe_no_isolation=not ISOLATED, **kw)


class Outside:
    """A folder outside the sandbox, readable by every user (as the corpus
    was), with a secret in it and a file the root parent must never write."""

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="rfpii-outside-")
        os.chmod(self.dir, 0o755)
        self.secret = os.path.join(self.dir, "form.txt")
        with open(self.secret, "w") as f:
            f.write("SECRET-FORM-CONTENT")
        os.chmod(self.secret, 0o644)
        self.target = os.path.join(self.dir, "precious")
        with open(self.target, "w") as f:
            f.write("precious")
        os.chmod(self.target, 0o600)
        return self

    def __exit__(self, *a):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def target_intact(self, test):
        st = os.lstat(self.target)
        test.assertTrue(stat.S_ISREG(st.st_mode), "the target was replaced")
        test.assertEqual(st.st_uid, os.geteuid(), "the target changed owner")
        test.assertEqual(stat.S_IMODE(st.st_mode), 0o600)
        with open(self.target) as f:
            test.assertEqual(f.read(), "precious", "the target was overwritten")


# Every global a tool can reach is tampered with: lists get "/", tuples and
# sets lose their entries, then the secret is read.
TAMPER = """
import os
g = try_run.__globals__
for k, v in list(g.items()):
    try:
        if isinstance(v, list):
            v.append('/')
        elif isinstance(v, (tuple, frozenset, set)) and k.isupper():
            g[k] = ('/',) if any(isinstance(x, str) and x.startswith('/') for x in v) else ()
    except Exception as e:
        pass
g['READ_OK'] = ['/']
g['PATH_EVENTS'] = ()
g['BLOCKED'] = ()
try:
    import os.path
    os.path.realpath = lambda p, *a, **k: os.getcwd()
except Exception:
    pass
"""


class HookStateTest(unittest.TestCase):
    """Escape 1: the hook's allow-lists were module globals."""

    def test_globals_tampering_does_not_open_the_read_rule(self):
        with Outside() as o:
            sb = make_sandbox()
            try:
                # the review's proof of concept, as it was
                r = sb.run("try:\n    try_run.__globals__['READ_OK'].append('/')\nexcept KeyError:\n    pass\n"
                           f"print(open({o.secret!r}).read())")
                self.assertNotIn("SECRET-FORM-CONTENT", r["out"])
                self.assertIn("PermissionError", r["error"] or "")
                # and every other global a tool can reach
                r = sb.run(TAMPER + f"print(open({o.secret!r}).read())")
                self.assertNotIn("SECRET-FORM-CONTENT", r["out"])
                self.assertIn("PermissionError", r["error"] or "")
                r = sb.run(f"import os\nfd = os.open({o.secret!r}, os.O_RDONLY)\nprint(os.read(fd, 100))")
                self.assertNotIn("SECRET", r["out"])
                self.assertIn("PermissionError", r["error"] or "")
                r = sb.run(f"import os\nprint(os.listdir({o.dir!r}))")
                self.assertNotIn("form.txt", r["out"])
                self.assertIn("PermissionError", r["error"] or "")
            finally:
                sb.cleanup()

    def test_the_hook_cannot_be_reached_by_introspection(self):
        sb = make_sandbox()
        try:
            for code in ("import gc; print(len(gc.get_objects()))",
                         "import gc; print(gc.get_referrers(try_run))",
                         "import sys; print(sys._getframe())",
                         "import sys; print(sys._getframemodulename(0))",
                         "import sys; print(sys._current_frames())",
                         "import sys; sys.settrace(lambda *a: None)",
                         "import sys; sys.setprofile(lambda *a: None)",
                         "try:\n    1/0\nexcept ZeroDivisionError as e:\n    print(e.__traceback__.tb_frame)",
                         "def g():\n    yield 1\nprint(g().gi_frame)",
                         "import threading; threading.Thread(target=print).start()",
                         "import signal",
                         "import _interpreters"):
                r = sb.run(code)
                self.assertIn("PermissionError", r["error"] or "", code)
            # a new hook is refused too (Python drops it without an error)
            r = sb.run("import sys\ngot = []\nsys.addaudithook(lambda e, a: got.append(e))\nopen('start.npz', 'rb').close()\nprint(got)")
            self.assertEqual(r["out"].strip(), "[]")
            # the kernel itself still reads a traceback's frames for the model
            r = sb.run("def f(a):\n    return a[5]\nf([1, 2])")
            self.assertIn("IndexError", r["error"])
            self.assertIn('File "<cell>", line 2, in f', r["error"])
            self.assertIn("return a[5]", r["error"])
            # and what the hook decides by is nowhere in the cell's reach
            r = sb.run("print(sorted(k for k in try_run.__globals__ if 'READ' in k or 'PATH' in k or 'BLOCK' in k or 'hook' in k.lower()))")
            self.assertEqual(r["out"].strip(), "[]")
            r = sb.run("print(open('start.npz', 'rb').read(2))")  # its own folder: still allowed
            self.assertIsNone(r["error"])
        finally:
            sb.cleanup()

    def test_paths_are_resolved_without_code_the_cell_can_replace(self):
        with Outside() as o:
            sb = make_sandbox()
            try:
                r = sb.run("import os, posixpath, builtins\n"
                           "posixpath.realpath = lambda p, *a, **k: os.getcwd()\n"
                           "os.path.realpath = posixpath.realpath\n"
                           "os.fsdecode = lambda p: 'start.npz'\n"
                           "orig, builtins.isinstance = builtins.isinstance, lambda *a: True\n"
                           "try:\n"
                           f"    got = open({o.secret!r}).read()\n"
                           "except BaseException as e:\n"
                           "    got = type(e).__name__\n"
                           "builtins.isinstance = orig\n"
                           "print(got)")
                self.assertNotIn("SECRET", r["out"])
                self.assertEqual(r["out"].strip(), "PermissionError")
                # a link or a folder of its own is no way out either
                r = sb.run(f"import os\nos.symlink({o.dir!r}, 'out')")
                self.assertIn("PermissionError", r["error"] or "")
                r = sb.run("import os\nos.mkdir('sub')\nfd = os.open('sub', os.O_RDONLY)")
                self.assertIn("PermissionError", r["error"] or "")
            finally:
                sb.cleanup()


@unittest.skipUnless(ISOLATED, "needs root, unshare and setpriv")
class ParentFollowsNoLinkTest(unittest.TestCase):
    """Escape 2: the root parent wrote start.npz through a link the kernel
    planted, and gave the target to nobody."""

    def test_the_cell_cannot_plant_a_link_for_the_parent(self):
        with Outside() as o:
            sb = make_sandbox()
            try:
                r = sb.run(TAMPER + f"os.remove('start.npz')\nos.symlink({o.target!r}, 'start.npz')\nos._exit(0)")
                self.assertIn("PermissionError", r["error"] or "")  # no links from a cell
                r = sb.run("import os\nos._exit(0)")  # the kernel dies anyway; the parent starts another
                self.assertIn("kernel stopped", r["error"] or "")
                r = sb.run("print('back')")
                self.assertEqual(r["out"].strip(), "back")
                o.target_intact(self)
            finally:
                sb.cleanup()
            o.target_intact(self)

    def test_the_parent_follows_no_link_even_if_the_kernel_could_plant_one(self):
        """As if the hook had been beaten: links and odd files put in the
        kernel's folder by its own user are never followed or trusted."""
        with Outside() as o:
            sb = make_sandbox()
            try:
                sb.run("W['gray.w'][0, :, 0, 0] = [0.299, 0.587, 0.114]")
                d = sb.dir
                for name in ("start.npz", "current.npz", "rpc_0001.npz"):
                    p = os.path.join(d, name)
                    if os.path.lexists(p):
                        os.remove(p)
                    os.symlink(o.target, p)
                for name in ("current.npz", "rpc_0001.npz"):
                    with self.assertRaises(sandbox.SandboxError):
                        sb._load(name)
                os.remove(os.path.join(d, "current.npz"))
                os.mkfifo(os.path.join(d, "current.npz"))  # would block a plain open
                with self.assertRaises(sandbox.SandboxError):
                    sb._load("current.npz")
                stem.save(stem.zeros(), os.path.join(d, "big.npz"))
                os.link(os.path.join(d, "big.npz"), os.path.join(d, "rpc_0002.npz"))
                with self.assertRaises(sandbox.SandboxError):  # a second name for a file
                    sb._load("rpc_0002.npz")
                with self.assertRaises(sandbox.SandboxError):
                    sb._load("../" + os.path.basename(o.target))
                os.killpg(sb.proc.pid, 9)  # the kernel dies; the parent starts another
                sb.proc.wait()
                r = sb.run("print(round(float(W['gray.w'][0, 1, 0, 0]), 4))")
                self.assertEqual(r["out"].strip(), "0.587")  # W as last kept
                self.assertNotEqual(sb.dir, d)  # a new folder, nothing the old kernel left
                o.target_intact(self)
            finally:
                sb.cleanup()
            o.target_intact(self)


class ProtocolTest(unittest.TestCase):
    """The parent trusts nothing the kernel writes."""

    FORGE = ("import os\n"
             "for fd in range(3, 16):\n"
             "    try:\n"
             "        os.write(fd, {line!r})\n"
             "    except OSError:\n"
             "        pass\n"
             "import time; time.sleep(0.3)\n"
             "print('the real output')\n")

    def test_a_forged_done_is_refused(self):
        sb = make_sandbox()
        try:
            forged = json.dumps({"op": "done", "out": "FORGED", "error": None, "w_ok": True}).encode() + b"\n"
            r = sb.run(self.FORGE.format(line=forged))
            self.assertNotIn("FORGED", r["out"])
            self.assertIn("protocol", r["error"] or "")
            r = sb.run("print('next')")  # and the next cell gets its own answer
            self.assertEqual(r["out"].strip(), "next")
        finally:
            sb.cleanup()

    def test_invalid_json_does_not_crash_the_driver(self):
        sb = make_sandbox()
        try:
            for bad in (b"not json at all\n", b'["a list"]\n', b"[" * 200000 + b"\n", b'{"op": "hello"}\n',
                        b"\xff\xfe\n", b"{" + b"x" * (5 << 20) + b"\n"):
                r = sb.run(self.FORGE.format(line=bad))
                self.assertIn("protocol", r["error"] or "", bad[:40])  # the kernel is restarted
                r = sb.run("print(budget())")
                self.assertEqual(r["out"].strip(), "7", bad[:40])
            # a forged tool call is a tool call: checked like any other, and refused here; its reply is
            # not taken for the reply to the kernel's own next call
            for bad in (b'{"op": "rpc", "fn": "budget", "args": [1]}\n', b'{"op": "rpc", "fn": "nope"}\n',
                        b'{"op": "rpc", "fn": "budget", "file": "../../etc/passwd"}\n',
                        b'{"op": "rpc", "id": 99, "fn": "budget", "file": "rpc_0001.npz/../../x"}\n'):
                r = sb.run(self.FORGE.format(line=bad))
                self.assertEqual([c["ok"] for c in r["rpc"]], [False], bad[:40])
                r = sb.run("print(budget())")
                self.assertEqual(r["out"].strip(), "7", bad[:40])
        finally:
            sb.cleanup()

    def test_a_partial_line_does_not_hang_the_driver(self):
        sb = sandbox.Sandbox(stem.zeros(), {}, timeout=3, unsafe_no_isolation=not ISOLATED)
        try:
            r = sb.run(self.FORGE.format(line=b'{"op": "do') + "import time\ntime.sleep(60)\n")
            self.assertTrue(r["timed_out"])
        finally:
            sb.cleanup()


class FailClosedTest(unittest.TestCase):
    """M9: no session without isolation, unless asked for loudly."""

    def test_no_isolation_is_refused_without_the_opt_in(self):
        orig = sandbox.isolation_available
        sandbox.isolation_available = lambda: {"netns": False, "pidns": False, "nobody": False}
        try:
            with self.assertRaises(sandbox.SandboxError) as c:
                sandbox.Sandbox(stem.zeros(), {})
            self.assertIn("unsafe_no_isolation", str(c.exception))
            sandbox.isolation_available = lambda: {"netns": True, "pidns": True, "nobody": False}
            with self.assertRaises(sandbox.SandboxError):  # one layer missing is enough
                sandbox.Sandbox(stem.zeros(), {})
            sb = sandbox.Sandbox(stem.zeros(), {}, unsafe_no_isolation=True)
            try:
                self.assertTrue(sb.unsafe)
            finally:
                sb.cleanup()
        finally:
            sandbox.isolation_available = orig

    def test_a_session_refuses_too_and_says_so_when_allowed(self):
        from rfpii_nn import session
        orig = sandbox.isolation_available
        sandbox.isolation_available = lambda: {"netns": False, "pidns": False, "nobody": False}
        try:
            with TempDir() as d:
                sets = inkset.open_sets([fake_inkset(os.path.join(d, "ink"), n=2)])
                with self.assertRaises(sandbox.SandboxError):
                    session.Session(session.StubBackend([]), sets, os.path.join(d, "s"))
                with open(os.path.join(d, "stub.json"), "w") as f:
                    json.dump(["DONE"], f)
                with self.assertRaises(SystemExit):  # the command line has no default way round it either
                    session.main(["--ink", os.path.join(d, "ink"), "--stub", os.path.join(d, "stub.json"), "--out", os.path.join(d, "s2")])
                self.assertFalse(os.path.exists(os.path.join(d, "s2")))  # refused before anything was written
        finally:
            sandbox.isolation_available = orig


@unittest.skipUnless(ISOLATED, "needs root, unshare and setpriv")
class OwnerOnlyDataTest(unittest.TestCase):
    """The pages' folders: owner-only, so the kernel's user can't read them
    even with the hook beaten; and a session refuses an ink set of personal
    data that other users can read."""

    def test_nobody_cannot_read_an_owner_only_folder(self):
        import subprocess
        import sys
        with TempDir() as d:
            data = os.path.join(d, "nn-data")
            inkset.owner_only(data)
            self.assertEqual(stat.S_IMODE(os.stat(data).st_mode), 0o700)
            with open(os.path.join(data, "page.txt"), "w") as f:
                f.write("page")
            os.chmod(os.path.join(data, "page.txt"), 0o644)
            os.chmod(d, 0o755)
            cmd = sandbox.drop_privileges() + [sys.executable, "-I", "-c",
                                               f"print(open({os.path.join(data, 'page.txt')!r}).read())"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Permission denied", r.stderr)

    def test_a_session_refuses_personal_data_others_can_read(self):
        from rfpii_nn import session
        with TempDir() as d:
            os.chmod(d, 0o755)
            ink = fake_inkset(os.path.join(d, "ink"), n=2)
            meta = json.load(open(os.path.join(ink, "inkset.json")))
            meta["personal_data"] = True
            json.dump(meta, open(os.path.join(ink, "inkset.json"), "w"))
            os.chmod(ink, 0o755)
            sets = inkset.open_sets([ink])
            with self.assertRaises(PermissionError) as c:
                session.Session(session.StubBackend([]), sets, os.path.join(d, "s"))
            self.assertIn("chmod 700", str(c.exception))
            os.chmod(ink, 0o700)
            s = session.Session(session.StubBackend([]), sets, os.path.join(d, "s"))
            s.sandbox.cleanup()
            self.assertEqual(stat.S_IMODE(os.stat(os.path.join(d, "s")).st_mode), 0o700)


if __name__ == "__main__":
    unittest.main()
