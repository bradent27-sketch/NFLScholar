"""Every `from data.<module> import name` in scripts/, tests/, ui/ and data/ must still resolve after a retirement.
Static (AST) - nothing in scripts/ is executed. Prints each unresolved (file, module, name); exit 1 if any."""
import ast
import glob
import importlib
import logging
import os
import sys

logging.disable(logging.WARNING)
os.chdir('E:/NFLScholar')
sys.path.insert(0, 'E:/NFLScholar')

MODS = {}
bad = []
files = [p for pat in ('scripts/*.py', 'tests/*.py', 'ui/*.py', 'ui/**/*.py', 'data/*.py', '*.py') for p in glob.glob(pat, recursive=True)]
for p in sorted(set(files)):
    if '/_' in p.replace('\\', '/') and 'ref' in os.path.basename(p):
        continue
    try:
        tree = ast.parse(open(p, encoding='utf-8').read())
    except SyntaxError as e:
        bad.append((p, 'SYNTAX', str(e)))
        continue
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('data.') and node.level == 0:
            if node.module not in MODS:
                try:
                    MODS[node.module] = importlib.import_module(node.module)
                except Exception as e:      # a module that cannot import at all is its own finding
                    MODS[node.module] = None
                    bad.append((p, node.module, f'IMPORT ERROR {type(e).__name__}: {e}'))
            m = MODS[node.module]
            if m is None:
                continue
            for alias in node.names:
                if alias.name != '*' and not hasattr(m, alias.name):
                    try:
                        importlib.import_module(f'{node.module}.{alias.name}')      # `from data import x` style submodule
                    except Exception:
                        bad.append((p, node.module, alias.name))
for b in bad:
    print('UNRESOLVED', *b)
print(f'{len(MODS)} data modules, {len(bad)} unresolved')
sys.exit(1 if bad else 0)
