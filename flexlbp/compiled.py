"""Compiled CPU inference for a trained FLEX-LBP layer (C, single precision, one thread).

Once a FLEXLBP layer is trained, its sampling offsets, thresholds and color transforms are constants, so the
descriptor is a fixed operator that can be compiled. `CompiledFLEXLBP` builds csrc/flexlbp_infer.c with the system C
compiler on first use (gcc or clang, Linux or macOS) and computes the same outputs as the layer:

    from flexlbp.compiled import CompiledFLEXLBP
    fast = CompiledFLEXLBP(layer)              # a trained FLEXLBP (point sampling, reflect padding)
    z = fast(x)                                # (N, 13824), the layer output; x: (N, 3, H, W) in [0, 1]
    zpp = fast.describe_postprocessed(x)       # (N, 3186), the same as flexlbp.postprocess(layer(x))

Single-precision rounding decides a few comparisons that sit exactly at their threshold, so a few codes per million
can land in another bin than with PyTorch (whose own CPU and GPU kernels also disagree at that level).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from .layer import BRANCHES

SOURCE = Path(__file__).resolve().parent / "csrc" / "flexlbp_infer.c"
CFLAGS = ["-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC"]


class _Branch(ctypes.Structure):
    _fields_ = [("M", ctypes.c_float * 9), ("steps", ctypes.c_float), ("ox", ctypes.c_float * 8),
                ("oy", ctypes.c_float * 8), ("thr", ctypes.c_float * 8), ("pad", ctypes.c_int)]


def _build_dir() -> Path:
    base = os.environ.get("FLEXLBP_BUILD_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")), "flexlbp")
    path = Path(base); path.mkdir(parents=True, exist_ok=True)
    return path


def load_library(compiler: str | None = None):
    """Compile (once per source version and flags) and load the C library."""
    cc = compiler or os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        raise RuntimeError("no C compiler found (gcc or clang); set CC or install one")
    tag = hashlib.sha256(SOURCE.read_bytes() + " ".join([cc, *CFLAGS]).encode()).hexdigest()[:16]
    lib_path = _build_dir() / f"libflexlbp_{tag}.so"
    if not lib_path.exists():
        tmp = lib_path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([cc, *CFLAGS, "-o", str(tmp), str(SOURCE), "-lm"], check=True)
        os.replace(tmp, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    f32p, i32p, f64p = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float32, np.int32, np.float64))
    lib.flex_alloc.restype = ctypes.c_void_p
    lib.flex_alloc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.flex_free.argtypes = [ctypes.c_void_p]
    lib.flex_counts.argtypes = [ctypes.c_void_p, f32p, ctypes.POINTER(_Branch), i32p]
    lib.flex_describe.argtypes = [ctypes.c_void_p, f32p, ctypes.POINTER(_Branch), f32p, f32p]
    lib.flex_time.argtypes = [ctypes.c_void_p, f32p, ctypes.c_int, ctypes.POINTER(_Branch), ctypes.c_int, f64p]
    return lib


class CompiledFLEXLBP:
    """Frozen copy of a trained FLEXLBP layer, computed in C. Not thread-safe: use one instance per thread."""

    def __init__(self, layer, compiler: str | None = None):
        self.params = (_Branch * 3)()
        with torch.no_grad():
            for n, b in enumerate(BRANCHES):
                br = layer.branches[b]
                if br.K != 8 or br.support_size != 1 or br.padding != "reflect":
                    raise ValueError("the compiled descriptor supports K=8, point sampling and reflect padding")
                ang = br.angles(); rad = br.effective_radii(ang)
                ox, oy = rad * torch.cos(ang), -rad * torch.sin(ang)
                p = self.params[n]
                p.M[:] = layer.color[b].weight.detach().float().cpu().reshape(-1).tolist()
                p.steps = float(torch.clamp(br.quantization_levels() - 1.0, min=1.0)) if br.input_quantization else 0.0
                p.ox[:] = ox.float().cpu().tolist(); p.oy[:] = oy.float().cpu().tolist()
                p.thr[:] = br.threshold.detach().float().cpu().tolist()
                p.pad = int(math.ceil(br.radius_max)) + 2
        self.pad = max(self.params[n].pad for n in range(3))
        self.lib = load_library(compiler)
        self._ws, self._shape = None, None

    def _workspace(self, H, W):
        if min(H, W) - 1 < self.pad:
            raise ValueError(f"images must be larger than {self.pad + 1} pixels on each side for this model")
        if self._shape != (H, W):
            self.close()
            self._ws = self.lib.flex_alloc(H, W, self.pad); self._shape = (H, W)
            if not self._ws:
                raise MemoryError("flex_alloc failed")
        return self._ws

    @staticmethod
    def _images(x):
        x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("expected RGB images (N, 3, H, W) in [0, 1]")
        return np.ascontiguousarray(x, dtype=np.float32)

    def _run(self, x, postprocessed):
        x = self._images(x); ws = self._workspace(x.shape[2], x.shape[3])
        z = np.zeros((len(x), 13824), np.float32); zpp = np.zeros((len(x), 3186), np.float32)
        for i in range(len(x)):
            self.lib.flex_describe(ws, x[i], self.params, z[i], zpp[i])
        return torch.from_numpy(zpp if postprocessed else z)

    def __call__(self, x):
        """The layer output, (N, 13824): l1-normalized branch histograms, l2-normalized once."""
        return self._run(x, False)

    def describe_postprocessed(self, x):
        """The postprocessed descriptor, (N, 3186): uniform-u2 projection, power normalization (alpha 0.7), l2."""
        return self._run(x, True)

    def counts(self, x):
        """Integer code counts, (N, 13824), in the layout of the layer output."""
        x = self._images(x); ws = self._workspace(x.shape[2], x.shape[3])
        out = np.zeros((len(x), 13824), np.int32)
        for i in range(len(x)):
            self.lib.flex_counts(ws, x[i], self.params, out[i])
        return torch.from_numpy(out)

    def time_per_image(self, x, postprocessed: bool = True):
        """Wall-clock milliseconds of each image, timed inside the C library after one warm-up image."""
        x = self._images(x); ws = self._workspace(x.shape[2], x.shape[3])
        ns = np.zeros(len(x), np.float64)
        self.lib.flex_time(ws, x, len(x), self.params, int(postprocessed), ns)
        return (ns / 1e6).tolist()

    def close(self):
        if self._ws:
            self.lib.flex_free(self._ws)
        self._ws, self._shape = None, None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
