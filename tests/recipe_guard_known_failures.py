"""Strict exceptions for pre-existing drift exposed by new recipe guard checks.

A new foundation check may identify failures in already published recipes. Each
entry maps a (recipe slug, check ID) pair to a specific reason ending in
``see #NNN`` for the issue responsible for the repair. For example, #244 covered
missing threshold objective assertions and #208 covered metric explanations.

A recipe change cannot add an exception or turn a previous pass into an expected
failure. A sweep removes an entry together with the underlying repair. The guard
uses strict xfail so leaving an exception for a passing recipe also fails CI.
"""

from __future__ import annotations

KNOWN_FAILURES: dict[tuple[str, str], str] = {}
