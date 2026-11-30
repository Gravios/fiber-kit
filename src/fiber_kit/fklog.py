#!/usr/bin/env python3
"""fklog -- one look for fiber-kit's run log.

fiber-kit's stages grew three ways of saying what they do:

    ▸ fiber-session · group 8 · 815,728 spikes        a block: a head line, then details indented under it
    [flag-collisions] flagged 48,296 (5.9%) ...      a bracket prefix on every line
    fiber-pcatree: in and out are the same stage     a "name:" prefix

fiber-pipeline sends every stage's stdout and stderr through `filter` (`python -m fiber_kit.fklog filter`),
which writes them all as blocks:

    ▸ flag-collisions · sirotaA-jg-000005-20120312 group 8: 815,728 spikes | score > 12.0
                        flagged 48,296 (5.9%): 44,578 by the score, ...
    ▸ fiber-pcatree · fiber-flag-collisions: in and out are the same stage (base); nothing recorded

A bracket or "name:" line whose name is the one before it continues that block (indented under its text);
another name starts a new block.  Lines of a native ▸ block pass through as they are.  Lines that are
none of these pass through unchanged, a carriage-return progress line too.  The stages themselves are not
changed: run alone, they print what they always printed.

Colour (the name, ✓ / ✗, warnings and errors) only when the output is a terminal; NO_COLOR (any value)
or FK_COLOR=0 turns it off, FK_COLOR=1 forces it.  FK_LOG=plain makes fiber-pipeline skip the filter.
"""
import os
import re
import sys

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


def head(name, text, style=None):
    """A block's head line: '▸ name · text' (or '▸ name' with no text).  Its details go indented by
    `indent(name)`."""
    st = style or Style(False)
    return f"{ARROW} {st.name(name)}" + (f" {DOT} {text}" if text else "")


def indent(name):
    return " " * (len(name) + 5)


class Formatter:
    """Turns a stage's lines into blocks; feed it one line at a time (without its newline)."""

    def __init__(self, style=None):
        self.st = style or Style(False)
        self.block = None          # the name of the block being written
        self.converted = False     # the block was made here (its indented lines get its indent)

    def _tint(self, text):
        plain = _ANSI.sub("", text)
        if _ERR.search(plain):
            return self.st.err(text)
        if _WARN.search(plain):
            return self.st.warn(text)
        return text

    def line(self, s):
        if not s.strip():
            self.block = None
            return s
        m = _NATIVE.match(s)
        if m:
            self.block, self.converted = m.group(1), False
            return f"{ARROW} {self.st.name(m.group(1))}{m.group(2)}{self._tint(m.group(3))}"
        m = _BRACKET.match(s) or _NAMED.match(s)
        if m:
            name, text = m.group(1), m.group(2)
            if name == self.block and self.converted:
                return indent(name) + self._tint(text)
            self.block, self.converted = name, True
            return head(name, self._tint(text), self.st)
        if s[:1] in (" ", "\t"):
            if self.block is not None and self.converted:
                return indent(self.block) + self._tint(s)
            return self._tint(s)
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
    try:
        filter_stream(sys.stdin.buffer, sys.stdout.buffer, Style(use_colour(sys.stdout)))
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
