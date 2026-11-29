"""Write the docs site's "what's new" banner from the newest release in CHANGELOG.md.

Run by ``make docs`` and ``make serve`` before great-docs builds the site. The banner
names the newest released version and links to its entry on the site's changelog page,
so it is correct after every release without anyone editing it by hand.

great-docs reads the banner from the ``announcement:`` block of ``great-docs.yml``.
This script rewrites only that block, and only when its text would change, so a build
leaves the file untouched until a new version is released.
"""
from __future__ import annotations

import pathlib
import re
import tomllib

REPO = pathlib.Path(__file__).resolve().parent.parent
CHANGELOG = REPO / "CHANGELOG.md"
CONFIG = REPO / "great-docs.yml"
PYPROJECT = REPO / "pyproject.toml"

# "## [0.30.1] - 2026-11-24"; "## [Unreleased]" is skipped
RELEASE_HEADING = re.compile(r"^## \[(\d[^\]]*)\]", re.MULTILINE)

# The block from "announcement:" up to the next top-level key or the end of the file
ANNOUNCEMENT_BLOCK = re.compile(r"^announcement:\n(?:  .*\n)*", re.MULTILINE)


def newest_release(changelog_text: str) -> str | None:
    """The first released version in the changelog, or None before the first release."""
    match = RELEASE_HEADING.search(changelog_text)
    return match.group(1) if match else None


def docs_url() -> str:
    """The published site, from ``[project.urls] Documentation`` in pyproject.toml."""
    with PYPROJECT.open("rb") as f:
        return tomllib.load(f)["project"]["urls"]["Documentation"].rstrip("/") + "/"


def announcement_block(version: str, site: str) -> str:
    """The great-docs ``announcement:`` block for *version*.

    The link points at the version's section on the changelog page, which great-docs
    builds from the GitHub releases with the tag ``v<version>`` as the section id. It is
    absolute because the banner sits on every page, including those under ``reference/``.
    """
    return (
        "announcement:\n"
        "  # Written by docs/_announcement.py from CHANGELOG.md; edit that script, not this block.\n"
        f'  content: "**spice-kernel-db {version}** is out: '
        f'[see what\'s new]({site}changelog.html#v{version})"\n'
        "  type: info\n"
        "  position: below-navbar\n"
        "  dismissable: true\n"
    )


def main() -> None:
    version = newest_release(CHANGELOG.read_text(encoding="utf-8"))
    if version is None:
        return
    config = CONFIG.read_text(encoding="utf-8")
    block = announcement_block(version, docs_url())
    if ANNOUNCEMENT_BLOCK.search(config):
        updated = ANNOUNCEMENT_BLOCK.sub(lambda _: block, config, count=1)
    else:
        updated = config.rstrip("\n") + "\n\n" + block
    if updated != config:
        CONFIG.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
