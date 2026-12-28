"""Opt-in full-library kernels for the paired experiment, with reference and shadow modes.

Build the shared library once before constructing a new study. No compilation in a
worker, no reduced candidate set, and no approximate cache keys.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np
import scipy

SOURCE = Path(__file__).resolve().with_name("fast_aero_kernel.c")
EXTENSION = ".dll" if os.name == "nt" else ".so"
LIBRARY = "paired_aero" + EXTENSION
FLAGS = ["-O3", "-std=c11", "-Wall", "-Wextra", "-fno-fast-math",
         "-ffp-contract=off", "-fexcess-precision=standard", "-shared"]
if platform.machine().lower() in ("amd64", "x86_64", "i386", "i686"):
    FLAGS += ["-mfpmath=sse", "-msse2"]
FLAGS += ["-static-libgcc"] if os.name == "nt" else ["-fPIC"]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _platform():
    return dict(source_sha256=_sha(SOURCE), flags=FLAGS, system=platform.system(),
                machine=platform.machine(), numpy=np.__version__, scipy=scipy.__version__,
                abi="paired_aero/1", library=LIBRARY)


def _check_build(folder):
    receipt = folder / "build.json"
    lib = folder / LIBRARY
    if not lib.is_file() or lib.is_symlink() or receipt.is_symlink():
        raise ValueError("missing or linked paired native library")
    d = json.loads(receipt.read_bytes())
    expected = _platform()
    if (any(d.get(k) != v for k, v in expected.items()) or not d.get("compiler")
            or d.get("sha256") != _sha(lib)):
        raise ValueError("native kernel build identity mismatch")
    return d


def build(folder, compiler="gcc"):
    """Publish into a new directory. Never overwrite a different or damaged build."""
    folder = Path(folder).resolve()
    if folder.exists():
        return _check_build(folder)
    path = shutil.which(compiler)
    if path is None:
        raise FileNotFoundError("C compiler required for the paired native kernel")
    compiler_id = subprocess.check_output([path, "--version"], text=True).splitlines()[0]
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "build"
        staging.mkdir()
        lib = staging / LIBRARY
        subprocess.run([path, *FLAGS, str(SOURCE), "-o", str(lib), "-lm"], check=True)
        receipt = dict(_platform(), compiler=compiler_id, sha256=_sha(lib))
        (staging / "build.json").write_text(json.dumps(receipt, sort_keys=True, indent=2),
                                           encoding="utf-8")
        try:
            staging.rename(folder)
        except OSError:
            # Simultaneous preflights must have built the same object.
            if not folder.is_dir() or _check_build(folder) != receipt:
                raise
    return _check_build(folder)


def _folder():
    name = os.environ.get("ADAPTIVE17_KERNEL_DIR")
    if not name:
        raise ValueError("set ADAPTIVE17_KERNEL_DIR to the recorded build directory")
    return Path(name).resolve(strict=True)


def identity():
    mode = os.environ.get("ADAPTIVE17_AERO", "reference")
    if mode not in ("reference", "checked", "native"):
        raise ValueError("ADAPTIVE17_AERO must be reference, checked, or native")
    spec = dict(mode=mode, schema="adaptive17/paired-aero/1")
    if mode != "reference":
        spec["build"] = _check_build(_folder())
    return spec


def _compare(name, reference, candidate):
    if len(reference) != len(candidate):
        raise RuntimeError("different kernel output count: " + name)
    for i, (a, b) in enumerate(zip(reference, candidate, strict=True)):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise RuntimeError(f"native {name} differs from reference at output {i}")
    return reference


class FullLibrary:
    """Per-worker, read-only layout copies for exactly the deployed P2 table."""

    def __init__(self, db, reach, expected):
        if expected != identity() or expected["mode"] not in ("checked", "native"):
            raise ValueError("unexpected paired kernel or reference configuration")
        self.shadow = expected["mode"] == "checked"
        self.spec = expected
        self.mismatch = None
        self.db = db
        self.reference_query = db._equal_lift
        self.reference_box = reach._coefficient_box
        self.count, self.n = len(db.ids), len(db.A)
        self.rows = list(range(self.count))
        self.indices = np.arange(self.count)
        if (reach.db is not db or self.count != 2091 or not 3 <= self.n <= 256
                or db.A.dtype != np.float64 or db.M.dtype != np.float64
                or db.c.dtype != np.float64 or len(db.M) < 2
                or db.c.shape != (self.count, 4, len(db.M)-1, self.n, 2)
                or not np.isfinite(db.c).all() or not np.isfinite(db.M).all()
                or not np.isfinite(db.A).all() or not np.all(np.diff(db.M) > 0)
                or not np.all(np.diff(db.A) > 0) or not self._all_rows()):
            raise ValueError("unexpected grid, shape, dtype, or geometry order")
        self.layout = np.ascontiguousarray(db.c.transpose(2, 0, 3, 4, 1))
        self.lift = np.ascontiguousarray(db.c[..., 0].transpose(2, 3, 1, 0))
        self.angles = np.array(db.A, copy=True, order="C")
        for array in (self.layout, self.lift, self.angles):
            array.flags.writeable = False
        self.lib = ct.CDLL(str(_folder() / LIBRARY))
        P, I, D = ct.c_void_p, ct.c_int, ct.c_double
        self.lib.query.restype = I
        self.lib.query.argtypes = [P, P, I, I, D, D, P, P, P]
        self.lib.envelope.restype = None
        self.lib.envelope.argtypes = [P, I, I, I, I, P, P, I, P, P]
        self.inverse_calls = self.full_boxes = self.reference_boxes = 0

    def _match(self, name, reference, args, result):
        # Some simulation layers classify exceptions as failed flights. Remember
        # a comparison error even if that layer converts it to a normal return.
        try:
            return _compare(name, reference(*args), result)
        except Exception as exc:
            self.mismatch = f"{name}: {type(exc).__name__}: {exc}"
            raise

    def assert_clean(self):
        if self.mismatch is not None:
            raise RuntimeError("paired kernel comparison failed: " + self.mismatch)

    def _all_rows(self):
        sub = self.db.candidates
        return (isinstance(sub, np.ndarray) and sub.dtype.kind in "iu"
                and np.array_equal(sub, self.indices))

    def query(self, mach, cl_des):
        if (not self._all_rows() or not isinstance(mach, (float, int, np.float64))
                or not isinstance(cl_des, (float, int, np.float64))
                or not np.isfinite(cl_des)):
            return self.reference_query(mach, cl_des)
        db = self.db
        db.check(mach)
        i = max(0, min(len(db.M)-2, int(np.searchsorted(db.M, mach, side="right"))-1))
        alpha, drag = np.empty(self.count), np.empty(self.count)
        feasible = np.empty(self.count, dtype=np.bool_)
        status = self.lib.query(self.layout[i].ctypes.data, self.angles.ctypes.data,
                                self.count, self.n, mach-db.M[i], cl_des, alpha.ctypes.data,
                                drag.ctypes.data, feasible.ctypes.data)
        if status:
            # Delegate all domain errors, including non-monotone lift, to the original code.
            return self.reference_query(mach, cl_des)
        self.inverse_calls += 1
        answer = alpha, drag, feasible
        if self.shadow:
            return self._match("inverse", self.reference_query, (mach, cl_des), answer)
        return answer

    def bounds(self, mach_lo, mach_hi, alo, ahi, indices):
        db = self.db
        if (not isinstance(indices, list) or len(indices) != self.count or indices != self.rows
                or not all(isinstance(u, (float, int, np.float64)) and np.isfinite(u)
                           for u in (mach_lo, mach_hi, alo, ahi)) or alo > ahi):
            self.reference_boxes += 1
            return self.reference_box(mach_lo, mach_hi, alo, ahi, indices)
        db.check(mach_lo)
        db.check(mach_hi)
        M = db.M
        ms = np.array([mach_lo, mach_hi] + M[(M > mach_lo) & (M < mach_hi)].tolist(), dtype=float)
        im = np.asarray(np.clip(np.searchsorted(M, ms, "right")-1, 0, len(M)-2), dtype=np.int32)
        dm = ms - M[im]
        first = max(0, int(np.searchsorted(db.A, alo, side="right"))-1)
        last = min(self.n-1, int(np.searchsorted(db.A, ahi, side="left")))
        if not 0 <= first <= last < self.n:
            self.reference_boxes += 1
            return self.reference_box(mach_lo, mach_hi, alo, ahi, indices)
        lo, hi = np.empty(self.count), np.empty(self.count)
        self.lib.envelope(self.lift.ctypes.data, self.count, self.n, first, last,
                          im.ctypes.data, dm.ctypes.data, len(ms), lo.ctypes.data, hi.ctypes.data)
        self.full_boxes += 1
        if self.shadow:
            return self._match("envelope", self.reference_box, (mach_lo, mach_hi, alo, ahi, indices),
                               (lo, hi))
        return lo, hi


def install(sim, *, morph, expected):
    """Install only on this process's environment, before any paired flight is started."""
    actual = identity()
    if actual != expected:
        raise ValueError("worker differs from sealed aerodynamic backend")
    db, reach = sim.db, sim.reachability
    current = getattr(db, "_paired_aero", None)
    if current is not None:
        if not morph or current.spec != actual:
            raise ValueError("different kernel already installed")
        return current
    if not morph or actual["mode"] == "reference":
        return None
    if "_equal_lift" in vars(db) or "_coefficient_box" in vars(reach):
        raise ValueError("unexpected aerodynamic override")
    worker = FullLibrary(db, reach, actual)
    db.__dict__.get("_equal_lift_cache", {}).clear()
    db.__dict__.get("_fixed_alpha_cache", {}).clear()
    db._paired_aero = worker
    db._equal_lift = worker.query
    reach._coefficient_box = worker.bounds
    return worker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    args = parser.parse_args()
    print(json.dumps(build(args.folder, args.cc), sort_keys=True))
