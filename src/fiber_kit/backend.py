# ════════════════════════════════════════════════════════════════════════════
#  backend.py — optional GPU (CuPy) acceleration for fiber-kit's hot kernels.
#
#  fiber-kit is numpy-native.  This module provides a thin array-module shim so
#  the flop-heavy, array-API-clean kernels (per-spike realignment, the whitening
#  transform) can run on an NVIDIA GPU via CuPy when available and enabled, while
#  the default path stays pure numpy and bit-identical.
#
#  Design:
#    - ON BY DEFAULT where it can be (0.87.5): FIBER_KIT_GPU unset or `auto` uses
#      CuPy when it imports and sees a device, and numpy otherwise -- never an
#      error, never a hard dependency.  FIBER_KIT_GPU=0 (off/false/no) keeps a
#      run on numpy; =1 asks for the GPU (still numpy without CuPy or a device).
#      use_gpu(True/False) overrides the variable for the process.
#    - A FORKED child of a process that opened a CUDA context cannot use it
#      (CUDA does not survive fork), so such a child stays on numpy: the stages
#      that fork workers (fiber-clean, fiber-recluster, fiber-unmix, ...) run
#      their workers on the CPU, the parent on the GPU.  Spawned workers start
#      fresh and detect for themselves.
#    - Kernels call xp() to get the active array module, move inputs onto the
#      device with asarray(), compute, and return a numpy array via asnumpy().
#      So callers are unchanged and GPU is purely internal acceleration; the
#      numpy code path (xp() is np) is exactly the former behaviour.
#    - GPU results are float; the GPU path is checked against numpy by
#      test/verify_optimizations.py --gpu, which needs real hardware (no CUDA in
#      CI/sandbox).
#
#  This mirrors the neurosuite-3 GPU-backend philosophy (kiloklustakwik): a
#  plain on/off switch with runtime auto-detection and a clean CPU fallback.
# ════════════════════════════════════════════════════════════════════════════
import os

import numpy as np

_state = {"want": None, "cp": None, "checked": False, "pid": None, "forked": False}

_OFF = ("0", "false", "no", "off")


def wanted_from_env():
    """FIBER_KIT_GPU -> True (on / auto, the default) or False (0/false/no/off)."""
    return os.environ.get("FIBER_KIT_GPU", "auto").strip().lower() not in _OFF


def _note_fork():
    """In a child forked after the parent opened CUDA: never use it (CUDA does not survive a fork)."""
    if _state["checked"] and _state["pid"] != os.getpid() and _state["cp"] is not None:
        _state.update(pid=os.getpid(), cp=None, forked=True)


def _detect():
    """Lazily import CuPy and confirm a usable device.  Caches the result per process: a child
    forked after the parent opened CUDA is put on numpy (CUDA does not survive a fork)."""
    pid = os.getpid()
    if _state["checked"] and _state["pid"] == pid:
        return _state["cp"] is not None
    _note_fork()
    if _state["forked"]:
        _state["checked"] = True
        return False
    _state["checked"] = True
    _state["pid"] = pid
    if _state["want"] is None:
        _state["want"] = wanted_from_env()
    if not _state["want"]:
        _state["cp"] = None
        return False
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:            # raises without a driver
            raise RuntimeError("no CUDA device")
        _state["cp"] = cp
        return True
    except Exception:
        _state["cp"] = None                   # no CuPy / no device -> numpy
        return False


def use_gpu(flag=True):
    """Force GPU on/off (overrides FIBER_KIT_GPU).  Returns the resulting state
    (False if a GPU was requested but CuPy/device is unavailable, or in a forked
    child of a process that holds a CUDA context)."""
    _note_fork()
    _state["want"] = bool(flag)
    _state["checked"] = False
    _state["cp"] = None
    return _detect()


def gpu_enabled():
    """True iff GPU acceleration is active for this process."""
    return _detect()


def backend_name():
    return "cupy" if gpu_enabled() else "numpy"


def xp():
    """The active array module — CuPy if enabled & available, else numpy."""
    return _state["cp"] if gpu_enabled() else np


def asarray(a, dtype=None):
    """Move `a` onto the active device (no-op on the numpy path)."""
    return xp().asarray(a, dtype=dtype) if dtype is not None else xp().asarray(a)


def asnumpy(a):
    """Bring an array back to host numpy (no-op on the numpy path)."""
    if gpu_enabled():
        return _state["cp"].asnumpy(a)
    return np.asarray(a)
