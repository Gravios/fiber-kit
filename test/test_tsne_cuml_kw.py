"""fiber_consensus._tsne_fit_cuml passes cuML's iteration count by the name the installed cuML takes.

cuML 26.6 removed TSNE's n_iter (renamed max_iter in 25.x); fiber-polish's island pass stopped with
"unexpected keyword argument 'n_iter'".  A stand-in cuml.manifold.TSNE checks each case: a cuML that
takes only max_iter, one that predates it (only n_iter) -- both get ee_iter + n_iter -- and
NEGATIVE CONTROL: a TypeError about another argument is not swallowed by the fallback.
"""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fiber_kit import fiber_consensus as fcs  # noqa: E402

ok = 0


def check(name, cond):
    global ok
    assert cond, name
    ok += 1
    print(f"  ok  {name}")


def install(cls):
    cuml = types.ModuleType("cuml")
    man = types.ModuleType("cuml.manifold")
    man.TSNE = cls
    cuml.manifold = man
    sys.modules["cuml"], sys.modules["cuml.manifold"] = cuml, man


seen = {}


class New:            # cuML >= 26.6: max_iter only
    def __init__(self, *, max_iter=None, **kw):
        if "n_iter" in kw:
            raise TypeError("__init__() got an unexpected keyword argument 'n_iter'")
        seen.clear(); seen.update(kw, max_iter=max_iter)

    def fit_transform(self, X):
        return np.zeros((len(X), 2), np.float32)


class Old:            # cuML before max_iter: n_iter only
    def __init__(self, *, n_iter=None, **kw):
        if "max_iter" in kw:
            raise TypeError("__init__() got an unexpected keyword argument 'max_iter'")
        seen.clear(); seen.update(kw, n_iter=n_iter)

    def fit_transform(self, X):
        return np.zeros((len(X), 2), np.float32)


class Picky:          # rejects another argument
    def __init__(self, **kw):
        raise TypeError("__init__() got an unexpected keyword argument 'learning_rate_method'")


X = np.random.default_rng(0).normal(size=(50, 4))
install(New)
Y = fcs._tsne_fit_cuml(X, 30, 1, ee_iter=125, n_iter=250)
check("cuML with max_iter only (26.6): max_iter = ee_iter + n_iter, no n_iter",
      seen.get("max_iter") == 375 and "n_iter" not in seen and Y.shape == (50, 2))
install(Old)
fcs._tsne_fit_cuml(X, 30, 1, ee_iter=125, n_iter=250)
check("cuML before max_iter: falls back to n_iter = ee_iter + n_iter", seen.get("n_iter") == 375)
install(Picky)
try:
    fcs._tsne_fit_cuml(X, 30, 1)
    raised = False
except TypeError as e:
    raised = "learning_rate_method" in str(e)
check("NEGATIVE CONTROL: a TypeError about another argument is raised, not retried", raised)
print(f"\ntest_tsne_cuml_kw: {ok} checks, 0 failed")
