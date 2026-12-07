#!/usr/bin/env python3
# test_custody_token_conformance.py — runs the shared chain-of-custody vectors
# (custody_vectors.tsv, an identical copy of the canonical table in neurosuite-3
# libneurosuite-core/test/) against neuro_io's variant-token parser.
#
# neurosuite-3 keeps three implementations of the token grammar in step with this
# table — custody.hpp (C++), ndm_custody (bash) and ndm_resolve_io (Python).
# fiber-kit's parse_variant_token is a FOURTH implementation, in a different repo,
# and until this runner existed nothing tied it to the other three: a change to the
# grammar there would have gone unnoticed here, and resolve_input would quietly stop
# matching the tokens neurosuite-3 writes.
#
# fiber-kit mirrors the token grammar and the class-aware resolution (classify /
# resolve / resolve_any).  method_of and parse_anchor describe a path classifier fiber-kit
# does not implement -- it composes paths with session_path -- so they are skipped, and the
# skipped kinds are REPORTED rather than silently ignored, so a kind added upstream shows up
# here as something to look at.
import os
import tempfile
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

try:
    from fiber_kit import neuro_io as nio
except ImportError:
    sys.path.insert(0, os.path.join(HERE, "..", "src", "fiber_kit"))
    import neuro_io as nio

VECTORS = os.environ.get("CUSTODY_VECTORS",
                         os.path.join(HERE, "custody_vectors.tsv"))

MIRRORED = ("method_token", "is_stderiv")

fails = 0
ran = 0
skipped = {}


def check(ok, what):
    global fails, ran
    ran += 1
    if not ok:
        print(f"FAIL: {what}")
        fails += 1


with open(VECTORS) as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        f = line.split("\t")
        kind = f[0]

        if kind == "method_token":
            # <token> <family> <kind> <order>; kind/order empty when absent.
            token = f[1]
            want = (f[2], f[3] or None, int(f[4]) if f[4] else None)
            spec = nio.parse_variant_token(token)
            check((spec.family, spec.kind, spec.order) == want,
                  f"parse_variant_token({token!r}) == {want} (got {tuple(spec)})")
            # variant_family stays consistent with the full parse.
            check(nio.variant_family(token) == want[0],
                  f"variant_family({token!r}) == {want[0]!r}")

        elif kind == "resolve_any":
            # Shared-artifact resolution: materialise the synthetic directory the
            # row describes, resolve, then remove it.  Same shape as the resolve
            # kind the other mirrors run.
            existing = [x for x in f[1].split(",") if x]
            with tempfile.TemporaryDirectory() as d:
                base = os.path.join(d, "sess")
                for suf in existing:
                    open(base + "." + suf, "w").close()
                r = nio.resolve_any(base, f[2], int(f[3]), f[4])
                check(os.path.basename(r.path) == f[5] and r.found == (f[6] == "1"),
                      "resolve_any [{}] {}/{}/'{}' -> {} found={} (got {} found={})".format(
                          f[1], f[2], f[3], f[4], f[5], f[6],
                          os.path.basename(r.path), int(r.found)))

        elif kind == "supersampled_res":
            # ONE tick .res per factor, named after the shared base-rate .res.
            existing = [x for x in f[1].split(",") if x]
            with tempfile.TemporaryDirectory() as d:
                base = os.path.join(d, "sess")
                for suf in existing:
                    open(base + "." + suf, "w").close()
                r = nio.supersampled_res(base, int(f[2]), int(f[3]), f[4])
                check(os.path.basename(r.path) == f[5] and r.found == (f[6] == "1"),
                      "supersampled_res [{}] {}/{}/'{}' -> {} found={} (got {} found={})".format(
                          f[1], f[2], f[3], f[4], f[5], f[6], os.path.basename(r.path), int(r.found)))

        elif kind == "resolve":
            # The contract's class-aware resolve(): Shared falls back method -> waveform token
            # (for a _D token) -> standard -> untagged; MethodSpecific is strict.
            existing = [x for x in f[1].split(",") if x]
            with tempfile.TemporaryDirectory() as d:
                base = os.path.join(d, "sess")
                for suf in existing:
                    open(base + "." + suf, "w").close()
                r = nio.resolve(base, f[2], int(f[3]), f[4])
                check(os.path.basename(r.path) == f[5] and r.found == (f[6] == "1"),
                      "resolve [{}] {}/{}/'{}' -> {} found={} (got {} found={})".format(
                          f[1], f[2], f[3], f[4], f[5], f[6],
                          os.path.basename(r.path), int(r.found)))

        elif kind == "classify":
            check(nio.classify_type(f[1]) == f[2], f"classify_type({f[1]!r}) == {f[2]!r}")

        elif kind == "is_stderiv":
            token, want = f[1], (f[2] == "1")
            got = nio.is_stderiv_variant(token)
            check(got == want, f"is_stderiv_variant({token!r}) == {want} (got {got})")

        elif kind == "waveform_token":
            got = nio.waveform_token(f[1])
            check(got == f[2], f"waveform_token({f[1]!r}) == {f[2]!r} (got {got!r})")

        elif kind == "supersample_of":
            got = nio.supersample_of(f[1])
            check(got == int(f[2]), f"supersample_of({f[1]!r}) == {f[2]} (got {got})")

        elif kind == "method_lag":
            spec = nio.parse_variant_token(f[1])
            want = (int(f[2] or 0), int(f[3] or 0))
            check((int(spec.lag or 0), int(spec.dims or 0)) == want,
                  f"method_lag({f[1]!r}) == {want} (got {(spec.lag, spec.dims)})")

        elif kind == "supersampled_token":
            got = nio.supersampled_token(f[1], int(f[2]))
            check(got == f[3], f"supersampled_token({f[1]!r}, {f[2]}) == {f[3]!r} (got {got!r})")

        elif kind == "base_rate_token":
            got = nio.base_rate_token(f[1])
            check(got == f[2], f"base_rate_token({f[1]!r}) == {f[2]!r} (got {got!r})")

        else:
            skipped[kind] = skipped.get(kind, 0) + 1

print(f"custody token conformance (fiber-kit): {ran} checks, {fails} failed")
if skipped:
    detail = ", ".join(f"{k}×{n}" for k, n in sorted(skipped.items()))
    print(f"  not mirrored by fiber-kit, skipped: {detail}")
    # drops_last: fiber-kit never reduces channels for PCA itself (it reads the
    # basis width), so it has no mirror of that rule.
    unexpected = sorted(set(skipped) - {"method_of", "parse_anchor", "drops_last"})
    if unexpected:
        print(f"  NOTE: unrecognised vector kind(s) {unexpected} — the canonical "
              f"table gained something; check whether fiber-kit should mirror it")
if fails == 0:
    print("ALL CUSTODY TOKEN CONFORMANCE TESTS PASS")
sys.exit(0 if fails == 0 else 1)
