import re

def apply(path, pairs, count=1):
    """Apply (old, new) text replacements, tolerant of CRLF/LF mixes: every newline in `old` matches \r?\n, and every
    newline in `new` is written as the line ending of the first match's neighbourhood (CRLF if the file is mostly CRLF)."""
    b = open(path, 'rb').read().decode('utf-8')
    crlf = b.count('\r\n') > b.count('\n') / 2
    nl = '\r\n' if crlf else '\n'
    for old, new in pairs:
        parts = old.split('\n')
        pat = r'\r?\n'.join(re.escape(p) for p in parts)
        hits = list(re.finditer(pat, b))
        assert len(hits) == count, (old[:90], len(hits))
        rep = new.replace('\n', nl)
        for m in reversed(hits):
            b = b[:m.start()] + rep + b[m.end():]
    open(path, 'wb').write(b.encode('utf-8'))
