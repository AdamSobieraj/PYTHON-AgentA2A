"""Port contract suites.

CLAUDE.md: every port has an in-memory/fake implementation *and* a shared
contract-test suite parameterized over all implementations. A suite here states
the port's observable behaviour once; ``tests/contracts/`` runs it against the
fake and against every real adapter, so an adapter cannot drift from the fake
without a red build.
"""
