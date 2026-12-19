#!/usr/bin/env python3
"""fklog -- one look for fiber-kit's run log.

fiber-kit's stages grew three ways of saying what they do:

    ▸ fiber-session · group 8 · 815,728 spikes        a block: a head line, then details indented under it
    [flag-collisions] flagged 48,296 (5.9%) ...      a bracket prefix on every line
    fiber-pcatree: in and out are the same stage     a "name:" prefix

fiber-pipeline sends every stage's stdout and stderr through `filter` (`python -m fiber_kit.fklog filter`),
which writes them all as compact blocks -- the head on a line of its own, the text under it by
FK_LOG_INDENT (4) spaces, each line wrapped to FK_LOG_WIDTH (80) at ' · ', ' | ', ', ' ... where it can be:

    ▸ flag-collisions
        sirotaA-jg-000005-20120312 group 8: 815,728 spikes | score > 12.0
        flagged 48,296 (5.9%): 44,578 by the score, 196 with another detection within
          21 samples (100 both; the score alone flags 51% of those)
    ▸ fiber-pcatree
        fiber-flag-collisions: in and out are the same stage (base); nothing recorded

A line whose name is the block's continues it, a native '▸ name · text' head of that name too (the head
is not repeated); another name starts a new block.  A native block's indented details keep their indent
past the block's own.  Lines that are
none of these pass through unchanged, a carriage-return progress line too.  The stages themselves are not
changed: run alone, they print what they always printed.

Colour (the name, ✓ / ✗, warnings and errors) only when the output is a terminal; NO_COLOR (any value)
or FK_COLOR=0 turns it off, FK_COLOR=1 forces it.  FK_LOG=plain makes fiber-pipeline skip the filter.
"""
import os
import re
import sys
import contextlib

ARROW = "▸"
DOT = "·"
_BRACKET = re.compile(r"^\[([A-Za-z0-9][\w.\-/]*(?: [\w.\-/]+)?)\] ?(.*)$")
_NAMED = re.compile(r"^((?:fiber|ndm)[\w-]*|fk|fk-[\w-]+): (.*)$")
_NATIVE = re.compile(rf"^{ARROW} (\S+)( {DOT} |$)(.*)$")
_WARN = re.compile(r"\b(WARNING|WARN|warning)\b")
_ERR = re.compile(r"\b(ERROR|Error|error|FAIL|FAILED|Traceback)\b")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def use_colour(stream=None):
    """Colour on `stream` (default stdout): FK_COLOR=1 forces it, NO_COLOR or FK_COLOR=0 turns it off,
    otherwise only on a terminal."""
    fc = os.environ.get("FK_COLOR", "")
    if fc == "1":
        return True
    if fc == "0" or "NO_COLOR" in os.environ:
        return False
    s = stream if stream is not None else sys.stdout
    try:
        return s.isatty()
    except (AttributeError, ValueError):
        return False


class Style:
    def __init__(self, on):
        self.on = bool(on)

    def _w(self, code, s):
        return f"\x1b[{code}m{s}\x1b[0m" if self.on and s else s

    def name(self, s):
        return self._w("1;36", s)

    def dim(self, s):
        return self._w("2", s)

    def ok(self, s):
        return self._w("32", s)

    def warn(self, s):
        return self._w("33", s)

    def err(self, s):
        return self._w("31", s)


def head(name, text=None, style=None):
    """A block's head line: '▸ name'.  Its text goes on the lines below, indented (`text` is accepted for
    older callers and ignored here -- Formatter puts it under the head)."""
    st = style or Style(False)
    return f"{ARROW} {st.name(name)}"


def indent(name=None):
    """The indent of a block's lines: FK_LOG_INDENT spaces (default 4, one tab stop), whatever the name."""
    return " " * _env_int("FK_LOG_INDENT", 4, 0, 16)


def _env_int(key, default, lo, hi):
    try:
        v = int(os.environ.get(key, "") or default)
    except ValueError:
        v = default
    return max(lo, min(hi, v))


def width():
    """The preferred line width: FK_LOG_WIDTH (default 80).  Not a hard limit: a line with no place to
    break is left long."""
    return _env_int("FK_LOG_WIDTH", 80, 40, 400)


_KEY = re.compile(r"^(\S+(?: \S+)?\s{2,})\S")          # "hf_frac      median ..." -> hang under the value
_SEPS = (" · ", " | ", "; ", " -- ", ", ", ": ")


def _depth(text):
    """Bracket depth before each character: a break inside ( ) or [ ] is a last resort."""
    d, out = 0, []
    for ch in text:
        out.append(d)
        if ch in "([{":
            d += 1
        elif ch in ")]}" and d:
            d -= 1
    out.append(d)
    return out


def wrap(text, first, width_=None):
    """`text` (no leading indent) as lines no wider than `width_` where it can be broken: `first` is the
    first line's indent; the others hang under a "key   value" line's value, or 2 further in.  Breaks
    after the furthest ' · ', ' | ', '; ', ' -- ', ', ', ': ' outside brackets that is past 40 % of the
    room, else at the furthest space outside brackets, else at any space.  A "key   value" line is not
    broken right after its key, and a word too long for the room is left long."""
    W = width_ or width()
    m = _KEY.match(text)
    key = len(m.group(1)) if m and len(m.group(1)) < 24 else 0
    hang = first + " " * (key or 2)
    out, pre = [], first
    while True:
        room = W - len(_ANSI.sub("", pre))
        if len(_ANSI.sub("", text)) <= room or room < 12:
            out.append(pre + text)
            return out
        dep = _depth(text)
        floor = key + 1 if pre is first else 1
        cut = -1
        for sep in _SEPS:
            i = text.rfind(sep, 0, room)
            while i >= 0 and dep[i]:
                i = text.rfind(sep, 0, i)
            if i >= max(room * 0.4, floor):
                cut = max(cut, i + len(sep.rstrip()))
        if cut < 0:
            spaces = [i for i in range(floor, min(room + 1, len(text))) if text[i] == " "]
            outside = [i for i in spaces if not dep[i]]
            cut = (outside or spaces or [-1])[-1]
        if cut < 0:                                     # nowhere to break in the room: at the next space
            i = text.find(" ", max(room, floor))
            if i < 0:
                out.append(pre + text)
                return out
            cut = i
        out.append(pre + text[:cut].rstrip())
        text = text[cut:].lstrip()
        pre = hang
        if not text:
            return out


class Formatter:
    """Turns a stage's lines into blocks; feed it one line at a time (without its newline).  A block is its
    head '▸ name' on a line of its own, then its text indented by FK_LOG_INDENT, each line wrapped to
    FK_LOG_WIDTH where it can be.  A head with the name of the block already open is not repeated: its text
    joins the block."""

    def __init__(self, style=None, width_=None):
        self.st = style or Style(False)
        self.W = width_ or width()
        self.block = None          # the name of the block being written
        self.base = 0              # the column the source indented its details to (native blocks)

    def _tint(self, text):
        plain = _ANSI.sub("", text)
        if _ERR.search(plain):
            return self.st.err(text)
        if _WARN.search(plain):
            return self.st.warn(text)
        return text

    def _body(self, text, extra=0):
        return [self._tint(x) for x in wrap(text, indent() + " " * extra, self.W)]

    def _open(self, name, text, base):
        out = []
        if name != self.block:
            out.append(head(name, None, self.st))
        self.block, self.base = name, base
        if text.strip():
            out += self._body(text.strip())
        return "\n".join(out)

    def line(self, s):
        if not s.strip():
            self.block = None
            return s
        m = _NATIVE.match(s)
        if m:
            return self._open(m.group(1), m.group(3), len(m.group(1)) + 5)
        m = _BRACKET.match(s) or _NAMED.match(s)
        if m:
            return self._open(m.group(1), m.group(2), 0)
        if s[:1] in (" ", "\t") and self.block is not None:
            t = s.expandtabs(4)
            lead = len(t) - len(t.lstrip(" "))
            return "\n".join(self._body(t.lstrip(" "), max(0, lead - self.base)))
        self.block = None
        return self._tint(s)


def filter_stream(src, dst, style=None):
    """Copy `src` (bytes) to `dst` (bytes) line by line through a Formatter.  A carriage-return segment
    (a progress line) is passed through as it is.  Never raises on what it reads."""
    f = Formatter(style)
    buf = b""
    while True:
        chunk = src.read1(65536) if hasattr(src, "read1") else src.read(65536)
        if not chunk:
            break
        buf += chunk
        while True:
            i_n, i_r = buf.find(b"\n"), buf.find(b"\r")
            cut = min(x for x in (i_n, i_r) if x >= 0) if (i_n >= 0 or i_r >= 0) else -1
            if cut < 0:
                break
            seg, end, buf = buf[:cut], buf[cut:cut + 1], buf[cut + 1:]
            if end == b"\r":
                dst.write(seg + end)
            else:
                text = seg.decode("utf-8", "replace")
                dst.write(f.line(text).encode("utf-8") + b"\n")
            dst.flush()
    if buf:
        dst.write(f.line(buf.decode("utf-8", "replace")).encode("utf-8"))
        dst.flush()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["filter"]:
        print("usage: python -m fiber_kit.fklog filter   (stdin -> stdout, as fiber-pipeline uses it)",
              file=sys.stderr)
        return 2
    with contextlib.suppress(BrokenPipeError, KeyboardInterrupt):
        filter_stream(sys.stdin.buffer, sys.stdout.buffer, Style(use_colour(sys.stdout)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
