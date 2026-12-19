"""Shared-memory backends (Phase 2A.1): standard library only, runs on Windows and Linux.

Every backend test runs against both backends (``shared_memory`` and ``mmap``) with real
``spawn``-ed reader and creator processes. Linux-only behaviour (tmpfs, tracker, orphans) is marked
``linux_only``: skipped on the Windows PC, to be run on the Orin and listed as pending there.

Run on Linux without numpy / Qt:  ``python3 -m unittest tests/test_shm_backend.py``
"""
from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "modules", "acquisition"))
import shm_backend as sb                                   # noqa: E402  (stdlib-only module, loaded by path)

IS_WINDOWS = sb.IS_WINDOWS
linux_only = unittest.skipIf(IS_WINDOWS, "Linux only (tmpfs / resource_tracker / orphan sweep)")
SIZE = 1 << 16
SPAWN = mp.get_context("spawn")
_COUNTER = __import__("itertools").count(1000)


# ── child-process bodies (module level so spawn can import them) ──────────────

def child_attach_read(backend, name, size, out):
    be = sb.create_backend(backend)
    seg = be.attach(name, size)
    mapping = seg.take_mapping()
    out.put(bytes(mapping[:5]))


def child_attach_then_die(backend, name, size, ready):
    be = sb.create_backend(backend)
    seg = be.attach(name, size)
    keep = seg.take_mapping()                                # noqa: F841 - held until the kill
    ready.put("attached")
    time.sleep(0.2)
    os._exit(9)                                              # killed while attached, nothing closed


def child_exit_now():
    os._exit(0)


def child_create_then_die(backend, out):
    be = sb.create_backend(backend)
    seg = be.create(sb.make_name("fi", 1), SIZE)
    keep = seg.take_mapping()                                # noqa: F841
    keep[:5] = b"dying"
    out.put(seg.name)
    time.sleep(0.2)
    os._exit(9)                                              # killed before any attach / unlink


def child_create_ack_unlink_die(backend, out, cmd):
    be = sb.create_backend(backend)
    seg = be.create(sb.make_name("fi", 2), SIZE)
    keep = seg.take_mapping()                                # noqa: F841
    keep[:5] = b"acked"
    out.put(seg.name)
    assert cmd.get(timeout=30) == "ack"                      # reader attached
    seg.unlink()                                             # unlink-on-ack
    out.put("unlinked")
    time.sleep(0.2)
    os._exit(9)                                              # creator killed right after unlinking


def _count_fds():
    if IS_WINDOWS:
        import psutil
        return psutil.Process().num_handles()
    return len(os.listdir("/proc/self/fd"))


# ── scenarios run in a clean interpreter so tracker output can be captured ─────

def scenario_shared_tracker(backend):
    """Creator + spawned reader share one resource_tracker; creator unlinks afterwards."""
    be = sb.create_backend(backend)
    seg = be.create(sb.make_name("sc", 1), SIZE)
    mapping = seg.take_mapping()
    mapping[:5] = b"hello"
    out = SPAWN.Queue()
    proc = SPAWN.Process(target=child_attach_read, args=(backend, seg.name, SIZE, out))
    proc.start()
    got = out.get(timeout=30)
    proc.join(30)
    assert got == b"hello" and proc.exitcode == 0, (got, proc.exitcode)
    assert os.path.exists(os.path.join(sb.SHM_DIR, seg.name)) or IS_WINDOWS
    seg.unlink()
    print("OK")


def scenario_independent_reader(backend):
    """The reader is an independent process tree (own tracker) and exits first."""
    be = sb.create_backend(backend)
    seg = be.create(sb.make_name("sc", 2), SIZE)
    mapping = seg.take_mapping()
    mapping[:5] = b"hello"
    code = ("import sys; sys.path.insert(0, %r); import shm_backend as sb;"
            "s = sb.create_backend(%r).attach(%r, %d); m = s.take_mapping(); assert bytes(m[:5]) == b'hello'"
            % (os.path.join(HERE, "..", "modules", "acquisition"), backend, seg.name, SIZE))
    subprocess.run([sys.executable, "-c", code], check=True)
    time.sleep(0.5)                                          # let the reader's tracker act
    again = be.attach(seg.name, SIZE)                        # still there after the reader exited
    assert bytes(again.take_mapping()[:5]) == b"hello"
    seg.unlink()
    print("OK")


def scenario_stdlib_default_attach(backend):
    """Control: the stdlib's own attach in an independent tree removes the creator's segment."""
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(create=True, size=SIZE)
    code = ("from multiprocessing import shared_memory as m; s = m.SharedMemory(name=%r); s.close()" % shm.name)
    subprocess.run([sys.executable, "-c", code], check=True)
    time.sleep(0.5)
    print("GONE" if not os.path.exists(os.path.join(sb.SHM_DIR, shm.name)) else "STILL_THERE")
    try:
        shm.close()
        shm.unlink()
    except FileNotFoundError:
        pass


def scenario_descriptor_limit(backend):
    """A low soft limit is raised on demand; an impossible one fails cleanly, never with EMFILE."""
    import resource
    be = sb.create_backend(backend)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    used = len(os.listdir("/proc/self/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (used + sb.FD_MARGIN + 8, hard))
    held, made = [], []
    for i in range(40):                                      # more than the soft limit allows
        seg = be.create(sb.make_name("fd", i), 1 << 16)
        made.append(seg)
        held.append(seg.take_mapping())
    assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] > used + sb.FD_MARGIN + 8, "limit was not raised"
    used = len(os.listdir("/proc/self/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (used + sb.FD_MARGIN + 3, used + sb.FD_MARGIN + 3))
    other = sb.create_backend(backend)
    names, segments = [], []
    try:
        for i in range(100, 160):
            seg = be.create(sb.make_name("fd", i), 1 << 16)
            names.append(seg.name)
            segments.append(seg)
            held.append(seg.take_mapping())
    except sb.SharedMemoryUnavailable as exc:
        assert "descriptors" in str(exc), exc
    else:
        raise AssertionError("the hard limit was exceeded without a clean error on create")
    try:                                                      # the reader hits the same wall on attach
        for _ in range(60):
            held.append(other.attach(names[0], 1 << 16).take_mapping())
    except sb.SharedMemoryUnavailable as exc:
        assert "descriptors" in str(exc), exc
        print("OK")
        return
    finally:
        for seg in made + segments:
            seg.unlink()
    raise AssertionError("the hard limit was exceeded without a clean error on attach")


def _run_scenario(name, backend):
    result = subprocess.run([sys.executable, os.path.abspath(__file__), name, backend],
                            capture_output=True, text=True, timeout=120)
    return result.returncode, result.stdout, result.stderr


# ── tests ─────────────────────────────────────────────────────────────────────

class BackendTests:
    """Mixed into one TestCase per backend."""

    backend = None

    def setUp(self):
        self.be = sb.create_backend(self.backend)
        self.made = []
        self.maps = []

    def tearDown(self):
        for seg in self.made:
            seg.unlink()
        self.maps.clear()

    def new(self, size=SIZE):
        """A creator segment; its mapping is kept in ``self.maps[-1]`` (on Windows the name only
        lives while some handle is open, so a test must hold it)."""
        seg = self.be.create(sb.make_name("ut", next(_COUNTER)), size)
        self.made.append(seg)
        self.maps.append(seg.take_mapping())
        return seg

    # basics ---------------------------------------------------------------
    def test_create_attach_same_process(self):
        seg = self.new()
        self.maps[-1][:5] = b"abcde"
        other = self.be.attach(seg.name, SIZE)
        self.assertEqual(bytes(other.take_mapping()[:5]), b"abcde")
        self.assertEqual(seg.backing, sb.BACKING_WINDOWS if IS_WINDOWS else sb.BACKING_LINUX)

    def test_segment_keeps_no_reference_to_its_mapping(self):
        seg = self.be.create(sb.make_name("ut", next(_COUNTER)), SIZE)
        self.made.append(seg)
        self.assertIsNotNone(seg.take_mapping())
        self.assertIsNone(seg.take_mapping())

    def test_attach_missing_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            self.be.attach(sb.make_name("ut", 999), SIZE)

    def test_attach_with_too_large_a_size_is_refused(self):
        seg = self.new()
        with self.assertRaises((sb.SharedMemoryUnavailable, ValueError, OSError)):
            self.be.attach(seg.name, SIZE * 8)

    def test_a_reader_never_unlinks(self):
        seg = self.new()
        reader = self.be.attach(seg.name, SIZE)
        held = reader.take_mapping()                            # noqa: F841
        self.assertFalse(reader.unlink())
        again = self.be.attach(seg.name, SIZE)               # the name is still there
        self.assertIsNotNone(again.take_mapping())

    def test_unlink_is_idempotent_and_never_raises(self):
        seg = self.new()
        real = seg._unlinker
        seg._unlinker = _raise_oserror                        # a failing unlink must not escape a release path
        self.assertFalse(seg.unlink())
        self.assertIsNotNone(seg.unlink_error)
        self.assertFalse(seg.unlink())
        seg._unlinker, seg.unlinked = real, False             # put the real one back so the name is removed
        seg.unlink()

    # real reader process -------------------------------------------------------
    def test_reader_process_sees_creator_data(self):
        seg = self.new()
        mapping = self.maps[-1]
        mapping[:5] = b"hello"
        out = SPAWN.Queue()
        proc = SPAWN.Process(target=child_attach_read, args=(self.backend, seg.name, SIZE, out))
        proc.start()
        self.assertEqual(out.get(timeout=30), b"hello")
        proc.join(30)
        self.assertEqual(proc.exitcode, 0)
        mapping[:5] = b"still"                                # the creator keeps writing after the reader left
        self.assertEqual(bytes(self.be.attach(seg.name, SIZE).take_mapping()[:5]), b"still")

    def test_reader_exit_does_not_remove_the_segment_shared_tracker(self):
        code, out, err = _run_scenario("shared_tracker", self.backend)
        self.assertEqual(code, 0, err)
        self.assertIn("OK", out)
        self.assertNotIn("KeyError", err)
        self.assertNotIn("leaked", err)

    def test_reader_exit_does_not_remove_the_segment_independent_tree(self):
        code, out, err = _run_scenario("independent_reader", self.backend)
        self.assertEqual(code, 0, err)
        self.assertIn("OK", out)
        self.assertNotIn("leaked", err)

    # lifetime ---------------------------------------------------------------------
    def test_mapping_survives_every_other_reference_and_leaks_no_descriptor(self):
        before = _count_fds()
        views = []
        for i in range(30):
            seg = self.be.create(sb.make_name("lt", i), SIZE)
            mapping = seg.take_mapping()
            mapping[:3] = b"xyz"
            views.append(memoryview(mapping))                  # what a numpy view of the block holds
            seg.unlink()
            del seg, mapping
        self.assertTrue(all(bytes(v[:3]) == b"xyz" for v in views))
        grown = _count_fds() - before
        for view in views:
            view.release()
        views.clear()
        import gc
        gc.collect()
        after = _count_fds() - before
        # ``mmap`` keeps one duplicate descriptor per live mapping (Linux) - and no more than that;
        # every one must be gone once the last view of its mapping is.
        if not IS_WINDOWS:
            self.assertLessEqual(grown, 30 + 2, "more than one descriptor per live mapping")
        self.assertLessEqual(after, 2, "descriptors or handles outlive their mappings")

    def test_attach_leaks_no_descriptor_either(self):
        """A reader attaches every block of a scan: one descriptor per live mapping, none after."""
        seg = self.new()
        before = _count_fds()
        views = []
        for _ in range(30):
            views.append(memoryview(self.be.attach(seg.name, SIZE).take_mapping()))
        grown = _count_fds() - before
        for view in views:
            view.release()
        views.clear()
        import gc
        gc.collect()
        after = _count_fds() - before
        if not IS_WINDOWS:
            self.assertLessEqual(grown, 30 + 2, "more than one descriptor per attached mapping")
        self.assertLessEqual(after, 2, "descriptors or handles outlive their attached mappings")

    @linux_only
    def test_a_failing_reservation_fails_at_creation_and_leaves_no_name(self):
        """``_fallocate`` is the guard against SIGBUS on a full tmpfs: force it to fail."""
        original = sb._fallocate
        sb._fallocate = lambda fd, size: (_ for _ in ()).throw(sb.SharedMemoryUnavailable("injected ENOSPC"))
        name = sb.make_name("fa", next(_COUNTER))
        try:
            with self.assertRaises(sb.SharedMemoryUnavailable):
                self.be.create(name, SIZE)
        finally:
            sb._fallocate = original
        self.assertFalse(os.path.exists(os.path.join(sb.SHM_DIR, name)), "a failed create left its name behind")

    @linux_only
    def test_a_request_larger_than_the_free_tmpfs_is_refused_before_anything_is_created(self):
        original = sb.free_bytes
        sb.free_bytes = lambda path=sb.SHM_DIR: SIZE // 2
        name = sb.make_name("fr", next(_COUNTER))
        try:
            with self.assertRaises(sb.SharedMemoryUnavailable):
                self.be.create(name, SIZE)
        finally:
            sb.free_bytes = original
        self.assertFalse(os.path.exists(os.path.join(sb.SHM_DIR, name)))

    # fault injection (attach / unlink / release) -----------------------------------
    def test_creator_killed_before_attach(self):
        out = SPAWN.Queue()
        proc = SPAWN.Process(target=child_create_then_die, args=(self.backend, out))
        proc.start()
        name = out.get(timeout=30)
        proc.join(30)
        self.assertEqual(proc.exitcode, 9)
        if IS_WINDOWS:
            with self.assertRaises(FileNotFoundError):         # nothing can be orphaned: the OS took it
                self.be.attach(name, SIZE)
        else:
            self.assertTrue(os.path.exists(os.path.join(sb.SHM_DIR, name)), "expected an orphan")
            removed = sb.sweep_orphans(match=lambda n: n == name)       # only this test's own orphan
            self.assertEqual(removed, [name])
            with self.assertRaises(FileNotFoundError):
                self.be.attach(name, SIZE)

    def test_reader_killed_while_attached(self):
        seg = self.new()
        mapping = self.maps[-1]
        mapping[:5] = b"alive"
        ready = SPAWN.Queue()
        proc = SPAWN.Process(target=child_attach_then_die, args=(self.backend, seg.name, SIZE, ready))
        proc.start()
        self.assertEqual(ready.get(timeout=30), "attached")
        proc.join(30)
        self.assertEqual(proc.exitcode, 9)
        mapping[:5] = b"after"                                  # the creator is unaffected
        self.assertEqual(bytes(self.be.attach(seg.name, SIZE).take_mapping()[:5]), b"after")
        self.assertTrue(seg.unlink())                           # and can still unlink

    def test_creator_killed_right_after_unlink_on_ack(self):
        out, cmd = SPAWN.Queue(), SPAWN.Queue()
        proc = SPAWN.Process(target=child_create_ack_unlink_die, args=(self.backend, out, cmd))
        proc.start()
        name = out.get(timeout=30)
        reader = self.be.attach(name, SIZE)
        mapping = reader.take_mapping()
        cmd.put("ack")
        self.assertEqual(out.get(timeout=30), "unlinked")
        proc.join(30)
        self.assertEqual(proc.exitcode, 9)
        self.assertEqual(bytes(mapping[:5]), b"acked")           # the reader keeps its data
        if not IS_WINDOWS:
            with self.assertRaises(FileNotFoundError):          # nobody can attach any more
                self.be.attach(name, SIZE)
            self.assertEqual(sb.sweep_orphans(match=lambda n: n == name), [])   # nothing of ours is left to sweep


def _raise_oserror():
    raise OSError(5, "injected unlink failure")


class SharedMemoryBackendTests(BackendTests, unittest.TestCase):
    backend = "shared_memory"

    @linux_only
    def test_attach_does_not_touch_the_tracker_but_create_registers(self):
        from multiprocessing import resource_tracker
        calls = []
        original = resource_tracker.register
        # recording only this test's segment: the GC of an unrelated Queue/Lock also talks to the tracker
        resource_tracker.register = lambda name, rtype: (
            calls.append((name, rtype)) if rtype == "shared_memory" else None) or original(name, rtype)
        try:
            seg = self.new()
            created = list(calls)
            self.be.attach(seg.name, SIZE).take_mapping()
            registered_by_attach = [c for c in calls if c not in created]
            patched = resource_tracker.register
        finally:
            resource_tracker.register = original
        self.assertTrue(any(seg.name in name for name, _ in created), "the creator stays registered")
        self.assertEqual(registered_by_attach, [], "an attach must not register")
        self.assertIsNot(patched, original)                    # (our recorder was still installed: nothing leaked in)

    @linux_only
    def test_attach_restores_the_tracker_hook_even_when_it_fails(self):
        from multiprocessing import resource_tracker
        before = resource_tracker.register
        seg = self.new()
        self.be.attach(seg.name, SIZE).take_mapping()
        self.assertIs(resource_tracker.register, before, "a wrapper was left installed after an attach")
        with self.assertRaises(FileNotFoundError):
            self.be.attach(sb.make_name("ut", next(_COUNTER)), SIZE)
        self.assertIs(resource_tracker.register, before)

    @linux_only
    def test_creator_registration_removed_by_unlink_only(self):
        from multiprocessing import resource_tracker
        calls = []
        original = resource_tracker.unregister
        resource_tracker.unregister = lambda name, rtype: (
            calls.append(name) if rtype == "shared_memory" else None) or original(name, rtype)
        try:
            seg = self.new()
            self.be.attach(seg.name, SIZE).take_mapping()
            self.assertEqual(calls, [], "no unregister on attach")
            seg.unlink()
        finally:
            resource_tracker.unregister = original
        self.assertEqual(len(calls), 1)

    @linux_only
    def test_a_reader_whose_attach_fails_never_unlinks_the_creators_segment(self):
        """The stdlib calls ``self.unlink()`` inside ``__init__`` when its own mmap fails."""
        import multiprocessing.shared_memory as stdlib

        class FailingMmap:
            @staticmethod
            def mmap(*args, **kwargs):
                raise OSError(12, "injected ENOMEM")
            ACCESS_READ = 1

        seg = self.new()
        path = os.path.join(sb.SHM_DIR, seg.name)
        real = stdlib.mmap
        stdlib.mmap = FailingMmap
        try:
            with self.assertRaises(OSError):
                self.be.attach(seg.name, SIZE)
        finally:
            stdlib.mmap = real
        self.assertTrue(os.path.exists(path), "a failed reader removed the creator's name")
        self.assertEqual(bytes(self.be.attach(seg.name, SIZE).take_mapping()[:1]), b"\x00")


class MmapBackendTests(BackendTests, unittest.TestCase):
    backend = "mmap"


class DescriptorLimitTests(unittest.TestCase):
    @linux_only
    def test_descriptor_limit_is_raised_or_fails_cleanly(self):
        for backend in ("shared_memory", "mmap"):
            code, out, err = _run_scenario("descriptor_limit", backend)
            self.assertEqual(code, 0, (backend, err))
            self.assertIn("OK", out)


class LinuxOnlyTests(unittest.TestCase):
    @linux_only
    def test_stdlib_default_attach_in_an_independent_tree_removes_the_segment(self):
        """Control for the whole tracker design: if this stops being true the workaround is moot."""
        code, out, _ = _run_scenario("stdlib_default_attach", "shared_memory")
        self.assertEqual(code, 0)
        self.assertIn("GONE", out)

    @linux_only
    def test_orphan_sweep_keeps_live_owners_and_foreign_files(self):
        with tempfile.TemporaryDirectory() as folder:
            mine = sb.make_name("sw", 1)
            dead = sb.make_name("sw", 2, stamp=(2 ** 22 + 12345, 1))
            for name in (mine, dead, "unrelated.txt", "hsi_not_ours"):
                open(os.path.join(folder, name), "w").close()
            removed = sb.sweep_orphans(folder)
            self.assertEqual(removed, [dead])
            self.assertEqual(sorted(os.listdir(folder)), sorted([mine, "unrelated.txt", "hsi_not_ours"]))

    @linux_only
    def test_a_full_tmpfs_is_an_error_at_creation_not_a_sigbus(self):
        be = sb.create_backend("mmap")
        free = sb.free_bytes()
        with self.assertRaises(sb.SharedMemoryUnavailable):
            be.create(sb.make_name("big", 1), (free or 1 << 30) + (1 << 30))

    def test_tmpfs_check_uses_the_topmost_mount(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mounts")
            with open(path, "w") as handle:                    # a disk directory bind-mounted over a tmpfs
                handle.write("none /dev/shm tmpfs rw 0 0\n/dev/sda1 /dev/shm ext4 rw 0 0\n")
            self.assertIn("ext4", sb.tmpfs_check("/dev/shm", path))
            with open(path, "w") as handle:                    # and the reverse
                handle.write("/dev/sda1 /dev/shm ext4 rw 0 0\nnone /dev/shm tmpfs rw 0 0\n")
            self.assertIsNone(sb.tmpfs_check("/dev/shm", path))

    @linux_only
    def test_owner_alive_treats_an_unreaped_child_as_dead(self):
        """A killed child stays a zombie until its parent joins it: /proc still has its stat, with
        the start time unchanged. It is dead (its mutex-like locks never come back), not alive."""
        proc = SPAWN.Process(target=child_exit_now)
        proc.start()
        stamp = sb.process_stamp(proc.pid)
        deadline = time.time() + 30
        while time.time() < deadline and (sb._proc_stat(proc.pid) or ("?", 0))[0] != "Z":
            time.sleep(0.05)                                 # never join(), is_alive() or poll(): they reap
        try:
            self.assertEqual(sb._proc_stat(proc.pid)[0], "Z", "the child did not become a zombie")
            self.assertFalse(sb.owner_alive(*stamp), "an unreaped dead child looked alive")
        finally:
            proc.join(10)
        self.assertFalse(sb.owner_alive(*stamp))             # reaped: gone

    def test_owner_alive_checks_the_start_time_not_only_the_pid(self):
        pid, start = sb.own_stamp()
        self.assertTrue(sb.owner_alive(pid, start))
        self.assertTrue(sb.owner_alive(pid, 0))                # unknown start: existence only
        self.assertFalse(sb.owner_alive(pid, start + 50_000_000), "a reused pid looked like the creator")
        self.assertFalse(sb.owner_alive(2 ** 22 + 12345, start))

    @unittest.skipUnless(IS_WINDOWS, "the Windows psutil start stamp")
    def test_a_pid_recycled_within_a_second_is_not_the_creator(self):
        """The stamp is made from the same psutil value it is compared with: only rounding may differ.
        A tolerance of seconds would call a recycled pid (created within it) the dead process."""
        pid, start = sb.own_stamp()
        self.assertTrue(sb.owner_alive(pid, start + 2))
        for skew in (50, 600, 1500):
            self.assertFalse(sb.owner_alive(pid, start + skew), f"a process {skew} ms younger passed for it")

    @unittest.skipUnless(IS_WINDOWS, "os.kill(pid, 0) is no probe on Windows")
    def test_windows_liveness_without_psutil_sees_a_dead_child(self):
        proc = SPAWN.Process(target=child_exit_now)
        proc.start()
        pid = proc.pid
        proc.join(30)
        saved = sys.modules.get("psutil")
        sys.modules["psutil"] = None                           # import psutil -> ImportError
        try:
            self.assertTrue(sb.owner_alive(os.getpid(), 0))
            self.assertFalse(sb.owner_alive(pid, 0), "a finished child looked alive without psutil")
            self.assertFalse(sb.owner_alive(4_000_001, 0))
        finally:
            if saved is None:
                sys.modules.pop("psutil", None)
            else:
                sys.modules["psutil"] = saved

    @linux_only
    def test_the_start_stamp_has_no_wall_clock_term(self):
        ticks = sb._proc_start_ticks(os.getpid())
        self.assertIsNotNone(ticks)
        self.assertEqual(sb.own_stamp()[1], ticks)
        self.assertLess(ticks, 2 ** 40)                        # ticks since boot, not milliseconds since 1970

    def test_a_missing_shared_memory_adapter_falls_back_to_mmap(self):
        original = sb._check_shared_memory_internals
        sb._check_shared_memory_internals = lambda: "SharedMemory has no _mmap (injected)"
        try:
            self.assertEqual(sb.create_backend("shared_memory").name, "mmap")
        finally:
            sb._check_shared_memory_internals = original

    def test_sweep_at_startup_never_raises(self):
        original = sb.sweep_orphans
        sb.sweep_orphans = lambda *a, **k: (_ for _ in ()).throw(PermissionError("injected"))
        try:
            self.assertEqual(sb.sweep_at_startup(), [])
        finally:
            sb.sweep_orphans = original

    def test_sweep_is_a_noop_on_windows(self):
        if IS_WINDOWS:
            self.assertEqual(sb.sweep_orphans(), [])

    def test_tmpfs_check(self):
        with tempfile.TemporaryDirectory() as folder:
            def mounts(text):
                path = os.path.join(folder, "mounts")
                with open(path, "w") as handle:
                    handle.write(text)
                return path
            self.assertIsNone(sb.tmpfs_check("/dev/shm", mounts("none /dev/shm tmpfs rw 0 0\n")))
            self.assertIn("not RAM-only", sb.tmpfs_check("/dev/shm", mounts("/dev/sda1 /dev/shm ext4 rw 0 0\n")))
            self.assertIn("not a tmpfs mount point", sb.tmpfs_check("/dev/shm", mounts("/dev/sda1 / ext4 rw 0 0\n")))
            self.assertIn("cannot read", sb.tmpfs_check("/dev/shm", os.path.join(folder, "missing")))

    def test_names_roundtrip_and_reject_strangers(self):
        name = sb.make_name("s7", 3, stamp=(4242, 1700000000123))
        self.assertEqual(sb.parse_name(name), (4242, 1700000000123))
        for stranger in ("", "abc", "hsi_", "hsi_x_y_z_w", "psm_1234"):
            self.assertIsNone(sb.parse_name(stranger), stranger)

    def test_backend_selection(self):
        self.assertEqual(sb.create_backend("mmap").name, "mmap")
        with self.assertRaises(ValueError):
            sb.create_backend("nonsense")
        old = os.environ.get(sb.ENV_BACKEND)
        os.environ[sb.ENV_BACKEND] = "mmap"
        try:
            self.assertEqual(sb.create_backend().name, "mmap")
        finally:
            if old is None:
                del os.environ[sb.ENV_BACKEND]
            else:
                os.environ[sb.ENV_BACKEND] = old

    def test_shared_memory_internals_are_what_the_adapter_expects(self):
        self.assertIsNone(sb._check_shared_memory_internals())


if __name__ == "__main__" and len(sys.argv) >= 3:
    {"shared_tracker": scenario_shared_tracker, "independent_reader": scenario_independent_reader,
     "stdlib_default_attach": scenario_stdlib_default_attach,
     "descriptor_limit": scenario_descriptor_limit}[sys.argv[1]](sys.argv[2])
elif __name__ == "__main__":
    unittest.main()
