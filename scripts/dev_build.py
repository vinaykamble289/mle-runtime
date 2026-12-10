"""Build the native extension for in-tree development (no installation).

    python scripts/dev_build.py [--debug] [--sanitize address,undefined]

Configures CMake under build/dev with the current interpreter, builds the
pybind11 module and copies it next to mle_runtime/__init__.py. On Windows run it
from a Visual Studio developer prompt (or with vcvars64.bat loaded).
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--sanitize", default="")
    a = ap.parse_args()
    import pybind11
    build = os.path.join(ROOT, "build", "dev-debug" if a.debug else "dev")
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    cfg = ["cmake", "-S", ROOT, "-B", build, *gen, "-DSKBUILD=ON", f"-DPython_EXECUTABLE={sys.executable}",
           f"-Dpybind11_DIR={pybind11.get_cmake_dir()}", f"-DCMAKE_BUILD_TYPE={'Debug' if a.debug else 'Release'}"]
    if a.sanitize:
        cfg.append(f"-DMLE_SANITIZE={a.sanitize}")
    subprocess.check_call(cfg)
    subprocess.check_call(["cmake", "--build", build, "--config", "Debug" if a.debug else "Release"])
    built = [p for p in glob.glob(os.path.join(build, "**", "_core*"), recursive=True)
             if p.endswith((".pyd", ".so")) and os.path.isfile(p)]
    if not built:
        print("extension not found in build tree", file=sys.stderr)
        return 1
    for old in glob.glob(os.path.join(ROOT, "mle_runtime", "_core*")):
        if old.endswith((".pyd", ".so")):
            os.remove(old)
    dst = os.path.join(ROOT, "mle_runtime", os.path.basename(built[0]))
    shutil.copy2(built[0], dst)
    print("installed", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
