"""Resolve a revision for an optional comparison from the selected reference tree."""
from importlib.util import find_spec
import os
import re
from pathlib import Path
import subprocess


def checkout_revision(source):
    """Record the exact checkout for this run. Archives need an explicit revision."""
    return subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "--verify", "HEAD^{commit}"],
        text=True,
    ).strip()


def selected_revision():
    explicit = os.environ.get("QVAC_GRID_TEST_UPSTREAM_REVISION")
    if explicit:
        return explicit
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        # Standalone fixture generators run inside the reference environment.
        # Locate its editable checkout without importing the framework.
        spec = find_spec("sglang")
        if spec and spec.origin:
            source = Path(spec.origin).resolve().parents[2]
    if source and (Path(source) / ".git").exists():
        return checkout_revision(source)
    # A relative Git ref for tools that supply their own checkout to git show.
    return "HEAD"


REFERENCE_REVISION = selected_revision()


def matches_fixture_revision(revision):
    """A standalone recording must identify its commit even without a checkout."""
    return bool(isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{40}", revision)
                and REFERENCE_REVISION in ("HEAD", revision))
