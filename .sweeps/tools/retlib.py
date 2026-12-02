"""Edit helpers for the flag retirement. Every edit asserts what it matches so a wrong guess fails loudly.

  sub(path, old, new)                 exact text -> text, must match once (CRLF/LF tolerant)
  cut(path, first, last, max_lines, after=0)   delete the lines from the one line starting with `first` through the next line
                                      starting with `last` INCLUSIVE (+ `after` blank lines); at most max_lines lines
  cut_before(path, first, stop, max_lines)   same but stops BEFORE the line equal to `stop` (kept)
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from edlib import apply as _apply


def sub(path, old, new, count=1):
    _apply(path, [(old, new)], count=count)


def _lines(path):
    b = open(path, 'rb').read().decode('utf-8')
    crlf = b.count('\r\n') > b.count('\n') / 2
    return b.split('\r\n' if crlf else '\n'), ('\r\n' if crlf else '\n')


def _find_one(lines, text, start=0, what='line'):
    hits = [i for i in range(start, len(lines)) if lines[i].rstrip().startswith(text.rstrip())]
    assert len(hits) >= 1, f'{what} not found: {text[:90]!r}'
    return hits


def cut(path, first, last, max_lines=400, inclusive=True, after=0):
    lines, nl = _lines(path)
    hits = _find_one(lines, first, what='first')
    assert len(hits) == 1, f'first line matches {len(hits)} times: {first[:90]!r}'
    s = hits[0]
    ends = _find_one(lines, last, start=s + 1, what='last')
    e = ends[0] + (1 if inclusive else 0)
    for _ in range(after):
        assert lines[e].strip() == '', f'line after the cut is not blank: {lines[e][:60]!r}'
        e += 1
    n = e - s
    assert n <= max_lines, f'cut of {n} lines exceeds {max_lines}: {first[:60]!r} .. {last[:60]!r}'
    removed = lines[s:e]
    new = lines[:s] + lines[e:]
    open(path, 'wb').write(nl.join(new).encode('utf-8'))
    return removed


def cut_before(path, first, stop, max_lines=400, after=0):
    return cut(path, first, stop, max_lines=max_lines, inclusive=False, after=after)


def show(path, pattern, before=2, after=2):
    lines, _ = _lines(path)
    for i, l in enumerate(lines):
        if re.search(pattern, l):
            print(f'--- {path}:{i + 1}')
            print('\n'.join(lines[max(0, i - before): i + after + 1]))


def replace_block(path, first, last, new_text, max_lines=400):
    """Replace the lines from `first` through `last` (inclusive, same matching as cut) with `new_text` (no trailing newline needed)."""
    lines, nl = _lines(path)
    hits = _find_one(lines, first, what='first')
    assert len(hits) == 1, f'first line matches {len(hits)} times: {first[:90]!r}'
    s = hits[0]
    ends = _find_one(lines, last, start=s + 1, what='last')
    e = ends[0] + 1
    assert e - s <= max_lines, f'block of {e - s} lines exceeds {max_lines}'
    new = lines[:s] + new_text.rstrip('\n').split('\n') + lines[e:]
    open(path, 'wb').write(nl.join(new).encode('utf-8'))
