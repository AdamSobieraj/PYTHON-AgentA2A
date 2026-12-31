"""Fail if ``docker-compose.yml`` drifts from the pinned images.

CLAUDE.md: *"The same container images back local development … so 'works in
test' and 'works locally' mean the same thing."* ``tests/containers.py`` is the
single place a tag is written; this check is what makes a stale tag in the
compose file a gate failure rather than a surprise.

Exit status is the gate: non-zero means the compose file disagrees.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / 'docker-compose.yml'

#: The image this repository builds itself. Its tag moves with the release, so
#: it is not a third-party pin and tests/containers.py does not pin it.
LOCALLY_BUILT_PREFIX = 'agent-a2a:'


def _pinned_images() -> dict[str, str]:
    """Every ``*_IMAGE`` constant exported by ``tests/containers.py``."""
    sys.path.insert(0, str(ROOT))
    import tests.containers as containers

    exported: dict[str, str] = {}
    for name in dir(containers):
        if name.endswith('_IMAGE'):
            value = getattr(containers, name)
            if isinstance(value, str):
                exported[name] = value
    return exported


def main() -> int:
    text = COMPOSE.read_text(encoding='utf-8')
    declared = {
        line.split('image:', 1)[1].strip()
        for line in text.splitlines()
        if 'image:' in line and not line.strip().startswith('#')
    }
    declared.discard('')

    expected = set(_pinned_images().values())
    # The service image is built from this repo, not pulled from a registry, so
    # it is deliberately absent from the pinned set.
    unpinned = {
        name
        for name in declared
        if name not in expected and not name.startswith(LOCALLY_BUILT_PREFIX)
    }

    problems: list[str] = []
    missing = expected - declared
    if missing:
        problems.append(
            'compose is missing a pinned image that tests/containers.py declares: '
            + ', '.join(sorted(missing))
        )
    if unpinned:
        problems.append(
            'compose carries an image tag that tests/containers.py does not pin: '
            + ', '.join(sorted(unpinned))
        )

    for problem in problems:
        print(f'FAIL {problem}')
    if problems:
        return 1
    print(
        f'ok   docker-compose.yml matches tests/containers.py ({len(expected)} images)'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
