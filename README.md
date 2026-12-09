# spice-kernel-db

[![CI](https://github.com/michaelaye/spice-kernel-db/actions/workflows/ci.yml/badge.svg)](https://github.com/michaelaye/spice-kernel-db/actions/workflows/ci.yml)

Browse, get, and manage SPICE kernels and metakernels across NASA and ESA mission archives.

> **⚠️ 0.30 cleaned up the command line.** If you used spice-kernel-db before
> 0.30, these are the changes you will meet (the version jumped from 0.22 to
> mark them):
>
> - **Verbs were renamed:** `list` → `show`, `metakernels`/`mk` → `ls`,
>   `resolve` and `aliases` → `which`, `duplicates` → `stats`, `verify` → `check-local`,
>   `prune` → `clean`; since 0.32 `check` → `check-local` and `check --remote` →
>   `check-full`. The old names still run, print a one-line note, and go
>   away in 1.0.
> - **`outdated` walks every tracked metakernel** and reports; `update` shows the
>   same report, asks once and downloads (since 0.32; before, `update --execute`).
>   `get <name>` re-fetches one.
> - **Kernel roots:** the config key is `kernel_dirs = [...]`; one entry is the
>   normal case, more are allowed (`config add-root`), and a file with the old
>   `kernel_dir` still loads. Where a download lands is derived from what is
>   already on disk; there is no download target to configure.
> - **Scripts can read the exit code:** `check-local` and `check-full` return a sum of bits (1 a
>   kernel missing, 2 an entry does not resolve, 4 differs from the server),
>   an untracked name is 1, an ambiguous name or root is 2, a broken config
>   file is 78; a missing argument shows a picker at a terminal and exits 2
>   without one.
> - **The library is quiet** and `spice_kernel_db.__all__` is its public API:
>   `KernelDB(console=None)` prints nothing and downloads only with `yes=True`.
>
> The [CHANGELOG](https://github.com/michaelaye/spice-kernel-db/blob/main/CHANGELOG.md#0300---2026-11-23)
> has the full list; the [docs](https://michaelaye.github.io/spice-kernel-db/)
> are now generated from the code.

> **⚠️ CRITICAL: Update to v0.10.0 or later.** Versions before 0.10.0 contained a
> fuzzy filename matching bug that could silently create symlinks between
> *completely different* SPICE kernel files, causing **silent scientific data
> corruption** — SPICE loads valid but *wrong* data with no errors. **All users
> who used `spice-kernel-db get` or `spice-kernel-db update` are affected**,
> regardless of the dedup setting — the symlink creation code did not honor the
> per-mission dedup flag (also fixed in 0.10.0). Users who only used `scan` and
> single-kernel lookup (`which` today) are not affected. After updating,
> remove all symlinks in your kernel directories and re-run
> `spice-kernel-db update`. See [CHANGELOG.md](https://github.com/michaelaye/spice-kernel-db/blob/main/CHANGELOG.md)
> for recovery steps.

## What this tool does

1. **Mission setup**: Configure missions from NASA NAIF or ESA SPICE servers with an interactive dialog.

2. **Browse & get**: Browse available metakernels for a mission, then get one — the tool downloads all missing kernels automatically and makes the metakernel ready to use locally.
   `skd missions` lists every mission on NAIF's and ESA's servers that has metakernels, and where they come from. Missions whose metakernels exist only in NAIF's PDS archive bundles (Cassini, MRO, MSL, Juno, Akatsuki, Hayabusa2 and about 30 more) work the same way. A kernel is reused from disk only when it is the file the server has; `skd outdated` reports what changed, `skd update` performs it, `skd check-full` compares one metakernel with its server, and `skd diff bc_ops.tm` shows which kernels a new snapshot added, removed or replaced.

3. **Metakernel rewriting**: Rewrites `.tm` files for local use with **minimal edits** — only `PATH_VALUES` is changed, everything else stays identical to the original. A symlink tree bridges the gap between where the metakernel expects files and where they actually live on disk.

4. **Deduplication** (optional): Identifies identical kernel files across missions using SHA-256 hashing and replaces duplicates with symlinks. Per-mission opt-in — you can deduplicate some missions while keeping others untouched.

## Documentation

Full documentation is at [michaelaye.github.io/spice-kernel-db](https://michaelaye.github.io/spice-kernel-db/): a [user guide](https://michaelaye.github.io/spice-kernel-db/user-guide/) (usage, CLI, coverage, troubleshooting, a tutorial) and an [API reference](https://michaelaye.github.io/spice-kernel-db/reference/) generated from the docstrings with [great-docs](https://posit-dev.github.io/great-docs/). The site also publishes `llms.txt` and an agent skill for AI assistants.

## Installation

```bash
pip install spice-kernel-db
```

Or with conda:

```bash
conda install -c michaelaye spice-kernel-db
```

Or from source:

```bash
git clone https://github.com/michaelaye/spice-kernel-db
cd spice-kernel-db
pip install -e ".[dev]"
```

## Quick start

### Set up a mission

```bash
spice-kernel-db mission add
```

Interactive dialog: choose a server (NASA NAIF / ESA SPICE) → pick a mission from the list → configure deduplication preference.

### Browse available metakernels

```bash
spice-kernel-db browse JUICE
```

Shows all `.tm` files in the mission's remote `mk/` directory, grouped by base name with version counts. This works on a fresh install too: a mission that is not configured yet is looked up on NAIF and ESA and added (ESA when both list it), so `mission add` is only needed to choose a server yourself.

### Get a metakernel

```bash
spice-kernel-db get juice_ops.tm
```

Downloads the metakernel, checks which kernels you already have, downloads the missing ones in parallel, and creates symlinks so the `.tm` file works immediately.

### Use with spiceypy

```python
import spiceypy as spice
from spice_kernel_db import resolve_metakernel

spice.furnsh(str(resolve_metakernel("juice_ops")))
```

skd manages the kernel files and loads nothing; `resolve_metakernel` turns a
tracked name (filename, base name, path or URL) into the path to hand to
`furnsh`.

### Python API

The library is quiet: nothing prints unless you hand it a console, and a
download happens only with `yes=True`. `spice_kernel_db.__all__` is the public
API, documented in the [reference](https://michaelaye.github.io/spice-kernel-db/reference/).

```python
from spice_kernel_db import KernelDB, check, get, resolve_metakernel

# One call against the configured database
get("https://naif.jpl.nasa.gov/pub/naif/JUICE/kernels/mk/juice_ops.tm", yes=True)
report = check("juice_ops")          # verdicts and evidence; exit_code is a sum of bits
path = resolve_metakernel("juice_ops")

# Several operations in a row: keep a KernelDB; a console makes it print like the CLI
from rich.console import Console

with KernelDB(console=Console()) as db:
    db.browse_remote_metakernels(
        "https://naif.jpl.nasa.gov/pub/naif/JUICE/kernels/mk/", mission="JUICE",
    )
    db.deduplicate_with_symlinks(dry_run=True)   # preview
    db.deduplicate_with_symlinks(dry_run=False)  # execute
```

## Supported servers

| Server | URL |
|--------|-----|
| NASA NAIF | `https://naif.jpl.nasa.gov/pub/naif/` |
| ESA SPICE | `https://spiftp.esac.esa.int/data/SPICE/` |

Both use the same `<server>/<MISSION>/kernels/mk/` directory structure.

## Dependencies

- Python >= 3.12
- [DuckDB](https://duckdb.org/) >= 1.0
- [rich](https://rich.readthedocs.io/) >= 14.2
- [Typer](https://typer.tiangolo.com/) >= 0.27
- [yarl](https://yarl.aio-libs.org/) >= 1.9
- [requests](https://requests.readthedocs.io/) >= 2.31
- optional: [spiceypy](https://spiceypy.readthedocs.io/) >= 6.0 for `coverage` (`pip install 'spice-kernel-db[spice]'`)

## License

MIT
