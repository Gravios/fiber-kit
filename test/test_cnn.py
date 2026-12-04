"""fiber-cnn: the noise cluster explained by a per-block CNN, checked by the residual.

The fixture is test_unmix's synthetic group: three kept units A, B, C whose spikes really are in
the .fil, a cell D with no cluster, and noise-cluster rows of known kind -- one (a kept unit's spike
the sort left in the noise), collision (a kept unit plus a hidden or detected second one 8-24 samples
later), partial (a kept unit plus D), shadow (a second detection down a kept spike's flank), D alone.
One block, a small net (width 32, 800 steps) so the test runs in a minute or two on a CPU.

Checked: only the noise rows are explained and kept rows never move; one-unit rows are named as
their unit; collisions name both units; D alone -- a cell the net never saw -- is not passed off as
a known unit, and the residual check rejects D's spikes even with the closest known unit forced on
them while passing kept spikes with their own; the command writes the .clu that relabel() gives and a manifest
of every explained row, and the hierarchy (every explained detection under one collision cluster,
a child per kind and unit) under <out>_h with a table naming the children.
NEGATIVE CONTROL: detections of pure noise (in the same run) get a unit <= 3 % of the time.
Skipped when JAX / optax are not installed (pip install 'fiber-kit[cnn]').
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

try:
    import jax  # noqa: F401
    import optax  # noqa: F401
except ImportError:
    print("test_cnn: SKIP (no jax / optax; pip install 'fiber-kit[cnn]')")
    sys.exit(0)

from fiber_kit import fiber_cnn as fc             # noqa: E402
from fiber_kit import fiber_deconv as fd          # noqa: E402
from fiber_kit import fiber_unmix as fu           # noqa: E402
from fiber_kit import neuro_io as nio             # noqa: E402
from test_deconv import NSAMP, PEAK, SR, C        # noqa: E402
from test_unmix import A, B, CC, build            # noqa: E402

KW = dict(block_min=3.0, steps=800, width=32, batch=64)


def main():
    ok = 0

    def check(name, cond):
        nonlocal ok
        assert cond, name
        ok += 1
        print(f"  ok  {name}")

    rng = np.random.default_rng(3)
    fil, res0, clu0, truth0 = build(rng)
    read_raw = fd.memmap_reader(fil, np.arange(C))
    # NEGATIVE CONTROL rows in the same run: detections with nothing under them, in the noise cluster
    fake = np.sort(rng.choice(np.arange(3000, fil.shape[0] - 3000), 400, replace=False))
    fake = fake[np.abs(fake[:, None] - res0[None, :]).min(1) > 2 * NSAMP]
    res = np.r_[res0, fake]
    clu = np.r_[clu0, np.ones(len(fake), np.int64)]
    isfake = np.r_[np.zeros(len(res0), bool), np.ones(len(fake), bool)]
    tk = np.r_[truth0["kind"], np.full(len(fake), -9)]
    tk1 = np.r_[truth0["k1"], np.full(len(fake), -1)]
    tk2 = np.r_[truth0["k2"], np.full(len(fake), -1)]
    o = np.argsort(res, kind="stable")
    res, clu, isfake, tk, tk1, tk2 = res[o], clu[o], isfake[o], tk[o], tk1[o], tk2[o]
    noise_rows = clu == 1
    u = fc.cnn(read_raw, res, clu, NSAMP, PEAK, SR, todo=noise_rows, n_samples=fil.shape[0], log=print, **KW)
    check("one block, three classes", len(u["blocks"]) == 1 and u["blocks"][0]["classes"] == 3)
    check("only the noise rows are explained", np.array_equal(u["kind"] != fc.NONE, noise_rows))

    def rate(m, cond):
        m = m & noise_rows
        return float(cond[m].mean()) if m.any() else float("nan")

    one = rate(tk == fu.ONE, (u["kind"] == fc.ONE) & (u["k1"] == tk1))
    col = tk == fu.COLLISION
    both = rate(col, (u["kind"] == fc.COLLISION) & (u["k1"] == tk1) & ((u["k2"] == tk2) | (u["k3"] == tk2)))
    first = rate(col, np.isin(u["kind"], (fc.ONE, fc.COLLISION)) & (u["k1"] == tk1))
    wrong = rate(col, np.isin(u["kind"], (fc.ONE, fc.COLLISION)) & (u["k1"] != tk1))
    dalone = tk == fu.UNEXPLAINED
    d_named = rate(dalone, np.isin(u["kind"], (fc.ONE, fc.COLLISION)))
    d_net = rate(dalone, u["n_net"] > 0)
    print(f"      one: {one:.1%} as one of the right unit | collision: both {both:.1%}, the first {first:.1%}, "
          f"a wrong first unit {wrong:.1%} | D alone: the net names a unit for {d_net:.1%}, after the residual "
          f"check {d_named:.1%}")
    check("one-unit rows: >= 85 % named as one, the right unit", one >= 0.85)
    check("collisions: >= 60 % name both units, the one on the detection first", both >= 0.60)
    check("collisions: >= 80 % name the unit on the detection first, <= 3 % a wrong one", first >= 0.80 and wrong <= 0.03)
    check("D alone (a cell no class knows): <= 15 % passed off as a known unit", d_named <= 0.15)
    # the check itself: D's spikes with the closest known unit forced on them are rejected; kept spikes
    # with their own unit pass
    D = fc.block_data(read_raw, res, clu, np.arange(len(res)), fu.kept_mask(clu), NSAMP, PEAK, seed=0)
    bound = float(np.nanmax(u["resid_max"]))
    T = np.stack([t.ravel() for t in D["tmpl"]])
    Tn = T / np.linalg.norm(T, axis=1, keepdims=True)

    def forced(rows, k_of):
        r = []
        for i in rows:
            Xw = read_raw(int(res[i]) - fc.WIN // 2, int(res[i]) + fc.WIN // 2) / D["sd"]
            r.append(fc.residual(D, Xw, [(k_of(i, Xw), 0.0, 1.0)], NSAMP, PEAK))
        return np.array(r)

    def closest(i, Xw):
        c0 = fc.WIN // 2 - PEAK
        w = Xw[c0:c0 + NSAMP].ravel()
        return int(np.argmax(Tn @ (w / np.linalg.norm(w))))

    rd = np.flatnonzero(dalone & noise_rows)[:150]
    rk = np.flatnonzero(np.isin(clu, (A, B, CC)))[:300]
    own = forced(rk, lambda i, Xw: D["classes"].index(int(clu[i])))
    dd = forced(rd, closest)
    print(f"      residual check, bound {bound:.2f}: D with the closest unit forced on it rejected "
          f"{np.mean(dd > bound):.1%}; kept spikes with their own unit passed {np.mean(own <= bound):.1%}")
    check("the residual check rejects >= 90 % of D's spikes forced onto the closest known unit", np.mean(dd > bound) >= 0.90)
    check("and passes >= 90 % of kept spikes with their own unit", np.mean(own <= bound) >= 0.90)
    bad = rate(isfake, np.isin(u["kind"], (fc.ONE, fc.COLLISION)))
    print(f"      negative control: {bad:.1%} of {int(isfake.sum())} noise-only detections given a unit")
    check("NEGATIVE CONTROL: noise-only detections get a unit <= 3 % of the time", isfake.sum() >= 100 and bad <= 0.03)

    new, ids = fc.relabel(clu, u)
    check("kept rows are never relabelled", np.array_equal(new[~noise_rows], clu[~noise_rows]))
    check("collisions go into the unit on the detection",
          np.array_equal(new[u["kind"] == fc.COLLISION], u["k1"][u["kind"] == fc.COLLISION]))

    # a .res a few rows out of time order (as a realign leaves it) is explained the same, row for row
    sub = np.flatnonzero((res > 0) & (res < 40 * SR))                   # a small block, a short net
    rs, cs, ts = res[sub], clu[sub], noise_rows[sub]
    kw = dict(block_min=1.0, steps=60, width=16, batch=32)
    ua = fc.cnn(read_raw, rs, cs, NSAMP, PEAK, SR, todo=ts, n_samples=fil.shape[0], **kw)
    sw = rng.choice(len(rs) - 1, 20, replace=False)
    perm = np.arange(len(rs)); perm[sw], perm[sw + 1] = perm[sw + 1], perm[sw]          # swap 20 neighbours
    ub = fc.cnn(read_raw, rs[perm], cs[perm], NSAMP, PEAK, SR, todo=ts[perm], n_samples=fil.shape[0], **kw)
    check("a .res with rows out of time order: the same answer, given back in the caller's row order",
          (np.diff(rs[perm]) < 0).any() and all(np.array_equal(ub[k], ua[k][perm], equal_nan=True)
                                                 for k in ("kind", "k1", "k2", "dt1", "resid", "block")))

    # the hierarchy: every explained detection under one collision cluster, a child per kind and unit
    from fiber_kit import fiber_unmix_children as fuc
    parent, child, clp, table, P = fc.build_children(clu, u)
    expl = np.isin(u["kind"], (fc.ONE, fc.COLLISION, fc.SHADOW))
    check("hierarchy: every explained detection, and nothing else, is under the new collision cluster",
          P == int(clu.max()) + 1 and np.array_equal(parent == P, expl))
    check("hierarchy: kept and unexplained spikes keep their cluster as their self child",
          np.array_equal(parent[~expl], clu[~expl]) and np.array_equal(child[~expl], fuc.self_child(clu[~expl])))
    want = {(fc.KIND_NAMES[k], int(x)) for k in (fc.ONE, fc.COLLISION) for x in np.unique(u["k1"][u["kind"] == k])}
    want |= {("shadow", -1)} if (u["kind"] == fc.SHADOW).any() else set()
    got_t = {(kind, k) for _, kind, k, _ in table}
    check("hierarchy: one child per kind and unit, and one for the shadows; each child holds what it says",
          got_t == want and all(np.array_equal(child == ch, (u["kind"] == {"one": fc.ONE, "collision": fc.COLLISION,
                                "shadow": fc.SHADOW}[kind]) & ((u["k1"] == k) if k >= 0 else True)) for ch, kind, k, _ in table))
    check("hierarchy: nests (a child in one parent) and the .clp gives each child its parent",
          fuc.check_nesting(parent, child) and all(clp[ch - 1] == P for ch, _, _, _ in table))

    # the command
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "syn")
        fil.tofile(f"{base}.fil"); res.astype(np.int64).tofile(f"{base}.res.1")
        nio.write_clu(base, 1, clu, variant="stderiv", tag="clean")
        with open(f"{base}.yaml", "w") as f:
            f.write("acquisitionSystem: {nChannels: 8, samplingRate: 32552, nBits: 16}\n"
                    "spikeDetection:\n  channelGroups:\n"
                    "    - channels: [0,1,2,3,4,5,6,7]\n      nSamples: 42\n      peakSampleIndex: 21\n"
                    "      nFeatures: 3\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FK_")}
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        r = subprocess.run([sys.executable, "-m", "fiber_kit.fiber_cnn", base, "1", "--clu-method", "stderiv",
                            "--in", "clean", "--block-min", "3", "--steps", "800", "--width", "32"],
                           capture_output=True, text=True, env=env, timeout=1800)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:])
        check("fiber-cnn exits 0", r.returncode == 0)
        _, got = nio.read_clu_file(f"{base}.clu.stderiv.1.clean_cnn")
        check("the written .clu is relabel() of the same run", np.array_equal(got, new))
        man = f"{base}.cnn.stderiv.1.clean_cnn.tsv"
        with open(man) as fh:
            lines = fh.read().splitlines()
        check("the manifest has a row per explained detection",
              lines[0].split("\t") == list(fc.MANIFEST_COLS) and len(lines) - 1 == int(noise_rows.sum()))
        hp = {t: nio.read_clu_file(f"{base}.{t}.stderiv.1.clean_cnn_h")[1] for t in ("clu", "clc", "clp")}
        check("the command writes the hierarchy under <out>_h as build_children() gives it",
              np.array_equal(hp["clu"], parent) and np.array_equal(hp["clc"], child) and np.array_equal(hp["clp"], clp))
        with open(f"{base}.cnn.stderiv.1.clean_cnn_h.children.tsv") as fh:
            rows_t = [l.split("\t") for l in fh.read().splitlines()[1:]]
        check("the children table names every child with its parent, kind, unit and size",
              [(int(r[0]), int(r[1]), r[2], int(r[3]) if r[3] else -1, int(r[4])) for r in rows_t]
              == [(ch, P, kind, k, nsp) for ch, kind, k, nsp in table])
    code = ("import os; from fiber_kit import fiber_cnn as f; f._jax(); "
            "print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'))")
    env0 = {k: v for k, v in os.environ.items() if k != "XLA_PYTHON_CLIENT_PREALLOCATE"}
    env0["PYTHONPATH"] = os.path.join(HERE, "..", "src")
    r0 = subprocess.run([sys.executable, "-c", code], env=env0, capture_output=True, text=True)
    r1 = subprocess.run([sys.executable, "-c", code], env=dict(env0, XLA_PYTHON_CLIENT_PREALLOCATE="true"),
                        capture_output=True, text=True)
    check("JAX does not preallocate the GPU by default; a value the caller set is kept",
          r0.stdout.strip() == "false" and r1.stdout.strip() == "true")
    class _D:
        platform, id, device_kind = "gpu", 0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
    class _J:
        @staticmethod
        def devices():
            return [_D()]
    check("the startup line names the card", fc.device_line(_J) == "GPU 0: NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
          and fc.device_line(__import__("jax")) == "CPU")
    print(f"\ntest_cnn: {ok} checks, 0 failed")


if __name__ == "__main__":
    main()
