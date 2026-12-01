"""Smoke test for a built engine bundle. Imports engine modules and renders the engine's --help.

It never loads a model, opens a checkpoint, starts a server, or initialises Metal: it only proves the compiled
bundle is importable with the bundled interpreter and nothing reaches back to a source checkout.
Usage: <bundle>/python/bin/python3 smoke_import.py <bundle>
"""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

bundle = Path(sys.argv[1]).resolve()
python = bundle / "python" / "bin" / "python3"
lib = bundle / "lib"
env = {"HOME": str(bundle), "PATH": "/usr/bin:/bin", "PYTHONPATH": str(lib), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}

CODE = """
import importlib, os, sys
lib = os.environ["PYTHONPATH"]
for std in ("sqlite3", "ssl", "zlib", "json", "plistlib", "ctypes", "hashlib", "http.server"):
    importlib.import_module(std)      # stdlib pieces the engine needs must survive the size trimming
for name in ("veystrix", "veystrix.api_keys", "veystrix.cli", "veystrix.session",
             "veystrix.bench.telemetry", "veystrix.bench.memory", "veystrix.server",
             "veystrix.batch_scheduler", "veystrix.backends.cooperative",
             "veystrix.backends.cpp_engine", "veystrix.backends.cpp_generic",
             "veystrix.gguf", "veystrix.recipe", "veystrix.kv_policy", "veystrix.model_identity"):
    m = importlib.import_module(name)
    f = getattr(m, "__file__", None) or ""
    assert f.startswith(lib), f"{name} came from {f!r}, not the bundle"
# Text-only engine: these are pulled in transitively but no shipped runtime module imports them.
# opencv also carries an LGPL FFmpeg build. When adding a model that needs one of them, update
# this list together with the removal list in build_engine_bundle.sh.
for banned in ("cv2", "scipy", "mlx_audio", "sounddevice", "miniaudio", "pip"):
    try:
        importlib.import_module(banned)
    except ImportError:
        pass
    else:
        raise SystemExit(f"{banned} must not be in the bundle")
import mlx_vlm  # noqa: F401  (imports the package only; no model, no Metal session)
print("imports ok")
"""
for required in (python, lib / "veystrix/cli.pyc.enc", lib / "veystrix/session.pyc.enc", lib / "veystrix/backends/cpp_generic.pyc.enc", lib / "veystrix/gguf.pyc.enc", lib / "veystrix/bench/telemetry.pyc.enc", lib / "veystrix/bench/memory.pyc.enc"):
    if not required.is_file():
        sys.exit(f"mandatory bundle resource missing: {required}")
if not os.access(python, os.X_OK):
    sys.exit(f"bundled Python is not executable: {python}")
for args in (["-c", CODE], ["-m", "veystrix.engine_cli", "--version"]):
    r = subprocess.run([str(python), *args], env=env, cwd=str(bundle), capture_output=True, text=True, timeout=180)
    print(" ".join(args[:2]) if args[0] == "-m" else "import check", "->", r.returncode)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:], sep="\n")
        sys.exit(1)
if any(True for _ in lib.rglob("tests")):
    sys.exit("unexpected tests directory leaked into the bundle")
sys.exit(0)
