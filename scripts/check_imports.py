"""Import every first-party module and report failures.

Fast structural smoke check: every module under ``src/agent_a2a`` must import
without touching the network or a database.
"""

import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'

failures: list[str] = []
modules = sorted(p.relative_to(SRC).with_suffix('') for p in SRC.rglob('*.py'))

for path in modules:
    parts = path.parts
    name = 'agent_a2a' + ''.join(f'.{part}' for part in parts[1:])
    if parts[-1] == '__init__':
        name = 'agent_a2a' + ''.join(f'.{part}' for part in parts[1:-1])
    try:
        importlib.import_module(name)
    except BaseException as exc:
        failures.append(name)
        print(f'FAIL {name}: {type(exc).__name__}: {exc}')
        if '-v' in sys.argv:
            traceback.print_exc(limit=8)

print(f'\n{len(modules) - len(failures)}/{len(modules)} modules imported cleanly')
for name in failures:
    print(f'  - {name}')
sys.exit(1 if failures else 0)
