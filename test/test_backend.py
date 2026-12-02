#!/usr/bin/env python3
"""backend: the GPU is used by default where CuPy and a device are present, numpy otherwise;
FIBER_KIT_GPU=0 keeps a run on numpy; a forked child of a process holding CUDA stays on numpy.

No CUDA here: a stand-in `cupy` module (one device, or none) is put in sys.modules."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np                       # noqa: E402

from fiber_kit import backend as bk      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok:   " if ok else "  FAIL: ") + what)
    fails += 0 if ok else 1


def fake_cupy(devices):
    cp = types.ModuleType("cupy")

    def count():
        if devices is None:
            raise RuntimeError("no driver")
        return devices
    cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=count))
    cp.asarray = np.asarray
    cp.asnumpy = np.asarray
    return cp


def fresh(env=None, devices=1):
    """Reset the backend as a new process would see it."""
    if env is None:
        os.environ.pop("FIBER_KIT_GPU", None)
    else:
        os.environ["FIBER_KIT_GPU"] = env
    if devices == "missing":
        sys.modules["cupy"] = None                       # import cupy -> ImportError
    else:
        sys.modules["cupy"] = fake_cupy(devices)
    bk._state.update(want=None, cp=None, checked=False, pid=None, forked=False)


def main():
    print("default and FIBER_KIT_GPU:")
    fresh(None)
    check(bk.gpu_enabled() and bk.backend_name() == "cupy", "unset: on when CuPy sees a device")
    fresh("auto")
    check(bk.gpu_enabled(), "auto: on")
    for v in ("0", "off", "false", "no", "OFF"):
        fresh(v)
        check(not bk.gpu_enabled() and bk.xp() is np, f"FIBER_KIT_GPU={v}: numpy")
    fresh("1")
    check(bk.gpu_enabled(), "FIBER_KIT_GPU=1: on")
    print("CPU fallback:")
    fresh(None, devices="missing")
    check(not bk.gpu_enabled() and bk.xp() is np, "no CuPy: numpy, no error")
    fresh(None, devices=0)
    check(not bk.gpu_enabled(), "CuPy without a device: numpy")
    fresh(None, devices=None)
    check(not bk.gpu_enabled(), "CuPy without a driver: numpy")
    fresh("0")
    check(bk.use_gpu(True) and bk.gpu_enabled(), "use_gpu(True) overrides FIBER_KIT_GPU=0")
    check(not bk.use_gpu(False) and bk.xp() is np, "use_gpu(False) turns it off")
    print("fork:")
    fresh(None)
    check(bk.gpu_enabled(), "the parent is on the GPU")
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                         # the child
        os.close(r)
        a = bk.gpu_enabled()
        b = bk.use_gpu(True)
        os.write(w, f"{int(a)}{int(b)}{int(bk.xp() is np)}".encode())
        os._exit(0)
    os.close(w)
    got = os.read(r, 8).decode()
    os.waitpid(pid, 0)
    check(got == "001", f"a forked child stays on numpy, use_gpu(True) included ({got})")
    check(bk.gpu_enabled(), "the parent is still on the GPU")
    fresh(None)                                          # the parent never detected: a child detects itself
    pid = os.fork()
    if pid == 0:
        os._exit(0 if bk.gpu_enabled() else 1)
    _, st = os.waitpid(pid, 0)
    check(os.WEXITSTATUS(st) == 0, "a child of a parent that never opened CUDA detects for itself")
    sys.modules.pop("cupy", None)
    os.environ.pop("FIBER_KIT_GPU", None)
    print(f"test_backend: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
