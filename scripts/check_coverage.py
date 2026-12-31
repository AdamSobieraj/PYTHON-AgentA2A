"""Enforce the coverage rule from CLAUDE.md — the single place it is set.

CLAUDE.md requires 90% lines/statements for ``domain/``, ``schemas/``,
``observability/`` and config loading, and judges feature logic by behavior
rather than by percentage. So the threshold is *per layer*, which coverage.py's
global ``fail_under`` cannot express: this script runs the pure tiers once,
aggregates the report by layer, and fails only on the layers CLAUDE.md names.

The tiers run are the ones that need no Docker daemon (unit + contracts). The
Testcontainers tier is not included: a layer's coverage must not depend on a
daemon being reachable, or the gate is silently skipped in CI.

Usage::

    uv run python scripts/check_coverage.py    # runs the pure tiers, then gates
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'coverage.json'
PACKAGE = 'src/agent_a2a'

# The layers CLAUDE.md holds to 90%, matched against the path relative to the
# package. Anything not listed here is measured and printed but never fails.
ENFORCED_LAYERS: tuple[str, ...] = ('domain/', 'schemas/', 'observability/')
ENFORCED_FILES: tuple[str, ...] = ('config.py', 'config_loader.py')
MINIMUM = 90.0
# Everything CLAUDE.md does not hold to a percentage: feature logic is judged by
# behavior. It is still measured and printed, so a silent collapse is visible.
UNGATED = 'ungated (features/adapters/app/shared/ports)'


def _percent(totals: list[int] | None) -> float:
    if not totals or not totals[1]:
        return 0.0
    return 100.0 * totals[0] / totals[1]


def _lines(totals: list[int] | None) -> str:
    if not totals:
        return '(no files)'
    return f'({totals[0]}/{totals[1]} lines)'


def _layer_of(relative_path: str) -> str:
    """Return the layer key a module belongs to, or '' when it is ungated."""
    if relative_path in ENFORCED_FILES:
        return relative_path
    for layer in ENFORCED_LAYERS:
        if relative_path.startswith(layer):
            return layer
    return ''


def _package_relative(path: str) -> str:
    """Strip the package prefix so paths are relative to ``agent_a2a``."""
    prefix = f'{PACKAGE}/'
    return path[len(prefix) :] if path.startswith(prefix) else ''


def main() -> int:
    completed = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            'tests/unit',
            'tests/contracts',
            '-p',
            'no:cacheprovider',
            '--cov-report=json:coverage.json',
        ],
        cwd=ROOT,
        check=False,
    )
    if completed.returncode != 0:
        return completed.returncode

    data = json.loads(REPORT.read_text())['files']
    # layer -> [covered lines, statements]
    hits: dict[str, list[int]] = {}
    for path, payload in data.items():
        layer = _layer_of(_package_relative(str(path))) or UNGATED
        summary = payload['summary']
        totals = hits.setdefault(layer, [0, 0])
        totals[0] += summary['covered_lines']
        totals[1] += summary['num_statements']

    failures: list[str] = []
    print(f'\nCoverage — enforced at {MINIMUM:.0f}% (CLAUDE.md):')
    for layer in (*ENFORCED_FILES, *ENFORCED_LAYERS):
        percent = _percent(hits.get(layer))
        print(
            f'  {"ok  " if percent >= MINIMUM else "FAIL"} {layer:<24}'
            f' {percent:6.1f}%  ({_lines(hits.get(layer))})'
        )
        if percent < MINIMUM:
            failures.append(layer)

    print(
        f'  --   {UNGATED:<24} {_percent(hits.get(UNGATED)):6.1f}%'
        f'  ({_lines(hits.get(UNGATED))})'
    )

    if failures:
        print(f'\nCoverage gate failed for: {", ".join(failures)}')
        return 1
    print('\nCoverage gate passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
