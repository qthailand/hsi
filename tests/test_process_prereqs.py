"""Phase 2B.0: what the acquisition process needs before it can exist.

* the entry point is light: a ``spawn``-ed child re-imports ``__main__`` (here ``main.py``) and must not load
  Qt, sklearn, pyqtgraph or qdarktheme, print, or touch logging;
* ``import main`` still reaches everything the application module defines (existing code and tests use it);
* the engine side imports without Qt (the acquisition process never has a QApplication);
* ``AppConfig`` and ``CameraProfile`` cross a process boundary by pickle and come back equal;
* ``time.perf_counter_ns`` is one clock for both processes (motion windows compare stamps across them).
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import subprocess
import sys
import textwrap
from dataclasses import fields
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import process_probe as pp                                                    # noqa: E402

SPAWN = mp.get_context("spawn")
ENGINE_SIDE = ["modules.acquisition", "modules.acquisition.engine", "modules.acquisition.recorder",
               "modules.acquisition.scan_journal", "modules.acquisition.shared_blocks",
               "modules.acquisition.frame_store", "modules.camera", "modules.compute_runtime",
               "modules.smile", "modules.dark", "modules.preprocessing", "modules.saturation_mask",
               "modules.saturation_profile", "modules.spectral_processing", "modules.sharpness",
               "modules.frame_exchange", "config"]


def run_in_child(target, *args, timeout=120):
    parent, child = SPAWN.Pipe(duplex=False)
    proc = SPAWN.Process(target=target, args=(child, *args), daemon=True)
    proc.start()
    try:
        assert parent.poll(timeout), f"{target.__name__}: the child sent nothing"
        return parent.recv()
    finally:
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join(5)


def python(code: str, timeout=180) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout)


# ── the entry point is light ────────────────────────────────────────

def test_a_spawned_child_re_imports_main_without_the_gui_stack():
    """Exactly what ``multiprocessing.spawn`` does with the parent's ``__main__`` file in the child."""
    done = python(f"""
        import sys
        from multiprocessing import spawn
        spawn._fixup_main_from_path({str(ROOT / 'main.py')!r})
        heavy = sorted({{m.split('.')[0] for m in sys.modules if m.split('.')[0] in
                        ('PyQt5', 'pyqtgraph', 'qdarktheme', 'sklearn', 'hsi_app', 'numpy', 'cv2', 'scipy')}})
        print('LOADED', heavy)
    """)
    assert done.returncode == 0, done.stderr[-2000:]
    line = [l for l in done.stdout.splitlines() if l.startswith("LOADED")][0]
    assert line == "LOADED []", line                                   # not even numpy
    assert done.stdout.strip() == line                                  # nothing printed (the old main.py printed)


def test_importing_main_does_not_configure_logging_or_print():
    done = python("""
        import logging, sys
        before = list(logging.getLogger().handlers)
        import main
        assert list(logging.getLogger().handlers) == before and 'hsi_app' not in sys.modules
    """)
    assert done.returncode == 0 and done.stdout == "", done.stderr[-2000:] + done.stdout


def test_main_forwards_the_application_names():
    done = python("""
        import main
        assert 'hsi_app' not in __import__('sys').modules
        import hsi_app
        assert main.install_excepthook is hsi_app.install_excepthook
        assert main.apply_app_icon is hsi_app.apply_app_icon and main._ErrorReporter is hsi_app._ErrorReporter
        main._reporter = 'x'                    # assigning (monkeypatch) reaches the application module
        assert hsi_app._reporter == 'x' and main._reporter == 'x'
        del main._reporter
        assert not hasattr(hsi_app, '_reporter')
        try:
            main.no_such_name
        except AttributeError:
            print('OK')
    """)
    assert done.returncode == 0 and done.stdout.split()[-1] == "OK", done.stderr[-2000:] + done.stdout   # (hsi_app prints its switch interval)


def test_the_application_is_started_by_main_main_and_is_still_a_script():
    text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in text and "_app().main()" in text
    app = (ROOT / "hsi_app.py").read_text(encoding="utf-8")
    assert "def main():" in app and "sweep_at_startup()" in app and "QApplication(sys.argv)" in app


# ── the engine side has no Qt ───────────────────────────────────────

def test_the_engine_side_imports_without_qt():
    result = run_in_child(pp.imports, ENGINE_SIDE)
    assert result["errors"] == {}, result["errors"]
    assert result["heavy"] == [], result["heavy"]
    assert result["main_is_light"]


# ── what crosses the process boundary ───────────────────────────────

def _app_config():
    import config as cfg
    return cfg.AppConfig()


def test_app_config_pickles_and_comes_back_equal():
    config = _app_config()
    again = pickle.loads(pickle.dumps(config, protocol=pickle.HIGHEST_PROTOCOL))
    assert again == config and type(again) is type(config)
    assert {f.name for f in fields(again)} == {f.name for f in fields(config)}


def test_app_config_with_the_camera_profile_the_controller_attaches_crosses_a_spawn():
    from modules.contracts import CameraProfile
    config = _app_config()
    profile = CameraProfile.for_camera(ROOT / "camera_profiles", "poa", "Apollo-M MAX", "SN 1/2")
    config.camera_profile = profile                                    # as ScanController does
    result = run_in_child(pp.echo, config)
    back = result["blob"]
    assert back == config and back.camera_profile == profile and back.camera_profile.smile_folder == profile.smile_folder
    assert result["heavy"] == []                                       # unpickling the config loads no Qt


def test_camera_profile_pickles_with_its_folders():
    from modules.contracts import CameraProfile
    profile = CameraProfile.for_camera("profiles", "GigE", None, "123")
    again = pickle.loads(pickle.dumps(profile))
    assert again == profile and again.root == profile.root and again.dark_folder == profile.dark_folder
    assert again.backend == "gige" and again.known


def test_processing_and_other_config_groups_pickle():
    config = _app_config()
    for name in ("smile_map_folder", "saturation_tracking"):
        if hasattr(config, name):
            value = getattr(config, name)
            assert pickle.loads(pickle.dumps(value)) == value


# ── one clock ────────────────────────────────────────────────────────

def test_perf_counter_ns_is_one_clock_for_both_processes():
    """The motion window of a scan compares the camera / host stamps of one process with the stage's of
    another: a child's reading must fall between two readings of the parent."""
    import time
    for _ in range(3):
        before = time.perf_counter_ns()
        result = run_in_child(pp.clock, 5)
        after = time.perf_counter_ns()
        assert result["ns"] == sorted(result["ns"])
        assert before < result["ns"][0] and result["ns"][-1] < after, (before, result["ns"], after)
        assert after - before < 60e9                                   # (the child's start-up time bounds it)


def test_clock_resolution_is_fine_enough_for_a_line_rate_of_124_hz():
    import time
    samples = sorted({time.perf_counter_ns() for _ in range(20000)})
    steps = [b - a for a, b in zip(samples, samples[1:])]
    assert steps and min(steps) < 1e6                                  # finer than 1 ms (a frame is 8 ms)


# ── R9: the GUI's BLAS caps, and what a child inherits ───────────────

def _blas_child(conn):
    import os
    conn.send({n: os.environ.get(n) for n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                                              "HSI_GUI_BLAS_CAP", "HSI_ORIG_OMP_NUM_THREADS")})


def test_the_gui_caps_blas_at_two_threads_before_numpy_loads():
    """hsi_app sets the caps above every other import: the pools of the GUI process really have 2 threads."""
    done = python("""
        import hsi_app, numpy, sklearn
        from threadpoolctl import threadpool_info
        print('POOLS', sorted({d['num_threads'] for d in threadpool_info() if d['internal_api'] in ('openblas', 'mkl')}))
    """)
    assert done.returncode == 0, done.stderr[-2000:]
    assert [l for l in done.stdout.splitlines() if l.startswith("POOLS")] == ["POOLS [2]"], done.stdout


def test_the_value_the_gui_was_started_with_is_kept_for_children():
    env = {k: v for k, v in __import__("os").environ.items() if "NUM_THREADS" not in k and not k.startswith("HSI_")}
    done = subprocess.run([sys.executable, "-c", "import os, hsi_app\n"
                           "print('ORIG', os.environ.get('HSI_ORIG_OMP_NUM_THREADS'), os.environ.get('HSI_ORIG_MKL_NUM_THREADS'),"
                           " os.environ.get('OMP_NUM_THREADS'), os.environ.get('HSI_GUI_BLAS_CAP'))"],
                          cwd=ROOT, capture_output=True, text=True, timeout=180, env={**env, "OMP_NUM_THREADS": "11"})
    assert done.returncode == 0, done.stderr[-2000:]
    line = [l for l in done.stdout.splitlines() if l.startswith("ORIG")][0]
    assert line == "ORIG 11 None 2 2", line            # started with 11, MKL had none; the GUI runs at 2, marked


def test_acquisition_environment_policy():
    from modules.acquisition import process_env as pe
    gui = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "HSI_GUI_BLAS_CAP": "2",
           "HSI_ORIG_OMP_NUM_THREADS": "7"}
    out = pe.acquisition_environment(gui)
    assert out["OMP_NUM_THREADS"] == "7"                                   # what the GUI was started with
    assert out["MKL_NUM_THREADS"] is None and out["OPENBLAS_NUM_THREADS"] is None   # it had none: the default
    assert out["HSI_GUI_BLAS_CAP"] is None and out["HSI_ORIG_OMP_NUM_THREADS"] is None   # markers never leak
    benchmark = pe.acquisition_environment({**gui, "HSI_ACQ_BLAS_THREADS": "6"})
    assert {benchmark[n] for n in pe.BLAS_VARS} == {"6"}
    assert pe.acquisition_environment(gui, threads=3)["MKL_NUM_THREADS"] == "3"
    assert pe.acquisition_threads({"HSI_ACQ_BLAS_THREADS": "0"}) is None
    assert pe.acquisition_threads({"HSI_ACQ_BLAS_THREADS": "x"}) is None
    plain = pe.acquisition_environment({"OMP_NUM_THREADS": "4"})            # not started through the GUI
    assert plain["OMP_NUM_THREADS"] == "4" and "MKL_NUM_THREADS" not in plain
    assert 2 != pe.acquisition_threads({"HSI_ACQ_BLAS_THREADS": "5"})        # 2 is not a fixed requirement


def test_a_spawned_child_gets_the_policy_and_the_parent_keeps_its_caps(monkeypatch):
    import os
    from modules.acquisition import process_env as pe
    for name, value in {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                        "HSI_GUI_BLAS_CAP": "2", "HSI_ORIG_OMP_NUM_THREADS": "9"}.items():
        monkeypatch.setenv(name, value)
    overrides = pe.acquisition_environment()
    parent, child = SPAWN.Pipe(duplex=False)
    with pe.child_environment(overrides):
        proc = SPAWN.Process(target=_blas_child, args=(child,), daemon=True)
        proc.start()
        assert os.environ["OMP_NUM_THREADS"] == "9"                         # (inside the block)
    got = parent.recv()
    proc.join(10)
    assert got["OMP_NUM_THREADS"] == "9" and got["MKL_NUM_THREADS"] is None and got["OPENBLAS_NUM_THREADS"] is None
    assert got["HSI_GUI_BLAS_CAP"] is None and got["HSI_ORIG_OMP_NUM_THREADS"] is None
    assert os.environ["OMP_NUM_THREADS"] == "2" and os.environ["HSI_ORIG_OMP_NUM_THREADS"] == "9"   # restored
    assert os.environ["MKL_NUM_THREADS"] == "2"


def test_child_environment_restores_after_an_error():
    import os
    from modules.acquisition import process_env as pe
    os.environ.pop("HSI_PROBE_X", None)
    with pytest.raises(RuntimeError):
        with pe.child_environment({"HSI_PROBE_X": "1"}):
            assert os.environ["HSI_PROBE_X"] == "1"
            raise RuntimeError("boom")
    assert "HSI_PROBE_X" not in os.environ
