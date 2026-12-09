# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.34.0] - 2026-12-09

### Added

- `skd missions` lists every mission on the known servers that has metakernels,
  and where they come from: the server's `kernels/mk/` or a PDS archive bundle
  from the registry, with the configured ones marked (`--server`, `--all`,
  `--json`). `remote.known_missions()` returns the same rows. Before, only the
  interactive `mission add` showed the list, and it counted the 32 registry
  missions as having no metakernels.

### Removed

- Python 3.11 support. The minimum is now Python 3.12, and CI tests 3.12 to
  3.14. numpy's current releases on conda-forge (2.5) no longer build for 3.11.

## [0.33.0] - 2026-12-08

### Added

- `spice_kernel_db.cli.mount(parent, name, panel=None)` gives a host program its
  own copy of skd's command tree (#52). Verbs the host adds to it stay out of
  `skd --help` and out of other hosts in the same process. Under the mount, the
  hints skd prints name the host's command path (`plp spice get x.tm`, not
  `spice-kernel-db get x.tm`); `skd` itself still says `spice-kernel-db`.
- `skd diff` shows what changed between two versions of a metakernel: kernels
  added, removed, replaced by a newer version, or with changed content (#1).
  With one base name it compares the two newest tracked snapshots;
  `KernelDB.diff_metakernels()` returns the same as data.
- `tracked_metakernels(mission=None)` lists the metakernels tracked locally as
  `RegistryRow`s, the local counterpart of the remote listing (#8).
- `mission add --server NASA|ESA` names a known server without typing its URL
  (#34); the choices come from the known-server list and are case-insensitive.
  The message for a mission on several servers, and the hint `scan` prints for
  an unconfigured mission, now suggest `--server`.

## [0.32.0] - 2026-12-03

### Added

- The docs site shows a "what's new" banner under the navbar naming the newest
  release, linked to its changelog entry. `make docs` writes it from
  `CHANGELOG.md` (`docs/_announcement.py`), so it follows every release with no
  hand edit. `pyproject.toml` now lists the docs site as `Documentation`.

- Akatsuki (`VCO`) and Hayabusa2 (`HYB2`) can be browsed and downloaded (#62).
  Their metakernels exist only in NAIF's PDS4 archive bundles, so no server
  lists them; `mission_registry.toml` now records where they are, and a new
  `server` field on an entry lets `skd browse vco` and `skd mission add VCO`
  find such a mission by name. The JAXA DARTS server holds only older copies
  of the same bundles, so it is not added as a server.
- 30 more missions whose metakernels exist only in NAIF's PDS archive
  now work with `skd browse <mission>`, among them CASSINI, MRO, LRO, JUNO,
  MAVEN, MSL, MARS2020, MESSENGER, NEWHORIZONS, ORX and the MER rovers
  (`MER1`, `MER2`). The six missions that already have `kernels/mk/` are left
  as they were.

- A kernel that a second mission needs is moved out of the first mission's
  folder (#32). A NAIF generic kernel goes where NAIF keeps it, under
  `<kernel root>/generic_kernels/` (`lsk/naif0012.tls`,
  `spk/planets/de403s.bsp`; old versions sit beside current ones). Any other
  kernel goes to `<kernel root>/shared/<type>/`. Both missions link to it
  there, so deleting one mission's folder no longer breaks the other's
  metakernels. Its database row carries the mission `generic_kernels` or
  `shared`, which resolves without the cross-mission warning. Files in trees
  you scanned yourself are never moved.

### Changed

- The verbs say whether they contact a server and whether they act.
  `check` is now `check-local`, which never contacts a server, and
  `check --remote` is `check-full`, which runs the local verdicts and then
  compares each kernel with the server. `update` without `--execute` is now
  `outdated`, which only reports; `update` shows the same report, asks once,
  and performs it (`--yes` skips the question, and without a terminal it is
  needed). The old forms still run and print a one-line note: `check`,
  `check --remote`, and `update --execute`, which acts as `update --yes`.
  Plain `update` used to report only and now acts after asking.

- Symlinks skd writes inside one kernel root now have relative targets (#50),
  so a root synced to another machine, where it sits at another path, keeps
  working. This covers kernels shared between missions, `dedup` and
  `scan --archive`. Links across roots and `rewrite --link-root` trees stay
  absolute. Links written by earlier versions keep their absolute targets.

### Fixed

- The size check of `get`, `update`, `outdated` and `check-full` judges the
  file a metakernel entry actually loads, following a link, instead of a file
  found by name (#63). A mission whose own entry linked to the right content was
  reported against another mission's same-named copy, run after run; with
  BepiColombo, `naif0012.tls` was judged by Cassini's labelled copy.
- `check-full` compares a snapshot the server moved to `mk/former_versions/`
  there (#64), as `outdated` does. It reported `could not compare` with a 404.

- After its confirmation, `update` fetches again only the metakernels its
  report found work for, under the label "Updating metakernels". It walked
  every tracked metakernel a second time, labelled "Checking".

- `outdated` and `update` print their warnings after the progress bar
  instead of while it is drawn, where they were glued to the metakernel name
  under the bar or took its place. A kernel whose size differs from the
  server's is reported once per run, after the bar, in one table: the kernel
  and its folder, every metakernel that lists it (an alias by its own name),
  and both sizes. Without a console (scripts, `-v` logs) and from `get`, the
  same facts come as an outline per kernel.

- A NAIF generic kernel of another size than the mission's copy is reused only
  when it is exactly the size of NAIF's original on `generic_kernels`; a
  truncated or swapped copy is downloaded again instead of being trusted on its
  name. `check --remote` now uses the same rule, so it no longer reports a
  generic kernel that differs only by an archive label. The guide has a table of
  when skd reuses and when it downloads (`03-usage.qmd`).

- `update` without `--execute` no longer says "downloading it" for a kernel
  whose local size differs from the server's; a dry run says it would be
  downloaded.

- `get` and `update` link a kernel found by name in another mission only when
  its size equals the server's (#32). A same-named file of another size,
  such as a truncated download, was linked into the new mission unchecked.
  NAIF's generic kernels (`naif0012.tls`, `pck00010.tpc`, `de403s.bsp`, ...)
  are the exception: archives add a label to their comments, so the sizes
  differ while the data SPICE loads is identical, and the local copy is reused.
  The names come from NAIF's `generic_kernels` listing, old versions included.
- Kernels of a metakernel in a PDS3 archive volume (`extras/mk/`) resolve
  against the volume root, as the volume's `PATH_VALUES = ( './data' )`
  intends. They used to resolve inside `extras/mk/`, so no kernel was found.
- The `.tm` that `get` writes for such a PDS3 metakernel points its symbols at
  the mission folder, where the kernels are stored. It pointed at `mk/data`,
  so SPICE could not load it.

## [0.31.0] - 2026-11-28

### Added

- `skd update` asks the server for kernel sizes once per calendar day (#56).
  The sizes are cached in `remote_sizes.json` next to the database and reused
  by every later `update` that day; a kernel not asked about yet today is still
  asked, and each metakernel's `.tm` is fetched on every run. `--refresh` asks
  for every size again. `get` and `check --remote` never use the cache. In
  Python: `KernelDB.update_all(refresh=...)`, and `get_metakernel` /
  `update_metakernel` take a `size_cache`.
- A new user can browse without `mission add` first (#60). `skd browse JUICE`
  with JUICE unconfigured looks the name up on NAIF and ESA, adds the mission
  and browses it; when both servers list it, ESA is used and the output prints
  the commands to switch. `skd browse` with no missions runs the mission picker
  in a terminal, and prints both server addresses otherwise.
- The agent skill (`skill.md`) covers the CLI as well as the Python API: shell
  rows in its decision table (`skd browse`, `get -y`, `update`, `check`) and
  gotchas for `update` and for running without a terminal.

### Changed

- The version is written once, in `spice_kernel_db/_version.py`, and both
  `spice_kernel_db.__version__` and `skd --version` read it there instead of
  the installed package metadata. An editable install therefore reports the
  current version after a bump without being reinstalled. `pyproject.toml`
  takes the version from the same file at build time.
- `skd update --help` and the CLI page describe `--execute` as performing all
  available updates (missing kernels, alias moves, the archive offer), not
  only downloading missing kernels.
- Help texts follow #60: the root quick start and the no-database message
  start at `browse MISSION` (`mission add` only to pick a server yourself),
  `browse` names NAIF and ESA and says what omitting its argument does, and
  `-v` mentions `update`'s per-metakernel tables.
- `skd update` prints one summary table instead of every metakernel's full
  kernel table (#57). A progress bar, with the current metakernel on the line below it, shows the walk and disappears; the
  table gains a size column and lists each missing kernel under its
  metakernel. `skd -v update` keeps the per-metakernel tables. The
  "source gone" note is shorter (`skd clean --registry`). In Python:
  `get_metakernel` and `update_metakernel` take `quiet`, and their results
  and `update_all`'s carry `missing_kernels`. Needs rich 14.2 or newer.
- `skd update` handles snapshots the server archived and aliases that fell
  behind (#58). A snapshot moved to `mk/former_versions/` is reported as
  archived, not as "source gone", and its kernels are still checked; when no
  alias points at it, `--execute` offers to move the local copy to
  `mk/former_versions/` too. An alias such as `bc_stp.tm` whose server lists
  a newer snapshot is reported as an available update and repointed by
  `--execute`. Before, aliases were skipped, so they stayed on old versions.
  In Python: `update_all(archive=...)`, and each summary row has a `note`.

### Fixed

- `scan --archive` tracked a moved metakernel under the symlink it left
  behind, so `ls` showed it with 0 kernels while `show` listed them all (#51).
  The registry row now names the file where it lives. A row written that way
  before is moved to the file, with its source and acquisition time, by the
  next scan of either the old tree or the new place; re-scanning the old tree
  no longer adds a second row. Alias symlinks (`bc_map.tm`) stay as they are.

- `ParsedMetakernel.source` replaces `source_path` (#54). A metakernel parsed
  from a URL with `parse_metakernel_text` now keeps the URL unchanged, as a
  `yarl.URL`; it was stored as a `Path`, which turned `https://` into
  `https:/`. A file parsed with `parse_metakernel` gives its resolved `Path`,
  as before. `source_path` is gone; read `source` instead. New dependency:
  `yarl`.

- `get <name>` on a tracked snapshot the server had moved to
  `mk/former_versions/` failed with "unreachable" (#61). It now asks
  whether you want the archived copy (`-y` answers yes; without a terminal it
  exits 2 with that hint), then fetches it from there and moves the local
  copy to `mk/former_versions/`, as on the server. An untracked filename
  found only in `former_versions/` gets the same question instead of being
  fetched silently. In Python: `update_metakernel(archived=...)`.
- The red *Metakernel unreachable* panel of `get <name>` never showed and
  `get` exited 1 instead of 2: the handler for its base class `LookupError`
  came first. The panel is now shown, only for a file gone from both `mk/`
  and `former_versions/`.
- `clean --registry` deleted the row of a versioned snapshot the server had
  only moved to `mk/former_versions/`, because its old URL answers 404 (#59).
  It now probes the `former_versions/` copy first and keeps such rows, naming
  them in the output; a probe that gets no answer keeps the row too.
- `get` of a metakernel from `former_versions/` wrote a `.tm` whose
  `PATH_VALUES` pointed one directory too high, so its kernels did not load
  (#58). It is now kept in the local `mk/former_versions/`, as on the server.

- `skd coverage` no longer fails with "Cannot execute statement of type
  DELETE ... read-only mode" (#42). The command opens the database read-only,
  and `KernelDB.coverage_metakernel` then tried to cache its results. It now
  skips the cache on a read-only database and only returns the results, so
  `coverage` also works while another reader holds the database open.
- `--help` caught up with the 0.30 CLI rework where it had lagged:
  `coverage` describes its metakernel argument as the other commands do
  (it accepts a versionless base name too), `update`'s usage line no longer
  shows the hidden `[metakernel]` kept for the old `update <name>` form,
  `dedup` says it is a dry run unless `--execute`, and every visible
  command, `mission add/list/remove` included, ends with a "See also" line.

## [0.30.1] - 2026-11-23

### Changed

- The README opens with a note on what 0.30 changed at the command line
  (renamed verbs and their old names, `update` with `--execute`, the
  `kernel_dirs` list, exit codes, the quiet library). 0.30.0 went to PyPI before
  that note existed, so this release carries it to the PyPI page. The README
  also stops saying the docs are built with Quarto (they are built with
  great-docs since 0.30.0, with a user guide and a generated API reference),
  its Python examples use the quiet library correctly (`get(..., yes=True)`,
  `KernelDB(console=...)`, `resolve_metakernel()` for the path to `furnsh`),
  and the dependency list names Typer and requests. No code change.

## [0.30.0] - 2026-11-23

The version jumps from 0.22.3 to 0.30.0 to mark the CLI redesign: there are
no 0.23 to 0.29 releases. Everything below landed between 2026-11-19 and
2026-11-23 from the CLI review (#41, #43, #45 to #49, #53, #55).

### Changed

- **The documentation is built with great-docs** (#53). The API reference is
  generated from the docstrings of the public names (`great-docs.yml`
  `reference:`, kept equal to `spice_kernel_db.__all__` by a test); the
  hand-written `api.qmd` is gone and what it said now lives in those
  docstrings. The guides (motivation, design, usage, CLI, coverage, tutorial,
  troubleshooting) are unchanged in content, and `make docs` / `make serve`
  build and preview the site.

### Added

- **A quiet library and a declared public API** (#49, closes #6). Nothing
  under `spice_kernel_db` prints unless it is handed a `rich.console.Console`:
  `KernelDB(console=...)` is where tables, notes, progress bars and the
  download question go, and without one (the default) `get_metakernel`
  answers its own question with no and reports `aborted`. The CLI passes its
  console. Warnings go through the `spice_kernel_db` logger, which the CLI
  routes to stderr (INFO under `--verbose`). `spice_kernel_db.__all__` is
  the public API, listed in `docs/index.qmd` § Public API and held stable
  within a major version, with module-level `get`, `check`, `scan`,
  `register_metakernel`, `resolve_metakernel` and `metakernels_covering`
  that open the configured database per call. `config.py` neither prints
  nor prompts: a corrupt file raises `ConfigError` (the CLI prints the message
  and exits 78, the configuration-error code, instead of falling back to
  setup, which would have overwritten the file), `ensure_config()` with no file
  and no `seed_root` raises it too, and the first-run questions live in the
  CLI. `fetch_metakernel`, `list_remote_metakernels` and
  `resolve_kernel_urls` are no longer exported from the package (they stay
  in `spice_kernel_db.remote`). For a program that mounts the command tree
  under its own CLI, `spice_kernel_db.cli.app`,
  `spice_kernel_db.cli.exit_code(exc)` and
  `spice_kernel_db.cli.logging_to_stderr()` are the host contract
  (planetarypy's `plp spice`).
- **`check` answers three questions, each with its own exit bit** (#46).
  *present* (every listed kernel on disk, bit 1), *resolves* (every entry
  resolves through `PATH_VALUES` to the file the database knows, bit 2) and
  *matches remote* (sizes, with `--hash` also SHA-256, against the server,
  bit 4, only with `--remote`). The exit code is the sum, so a script can
  tell a missing kernel from a corrupt one, and the output never collapses
  into one tick. `--json` emits the verdicts and their evidence.
- **`doctor`** reports database health with no metakernel argument: poisoned
  supersession rows, kernel locations whose file is gone, tracked metakernels
  whose file is gone, and the table counts. It exits 1 only on poisoned rows
  (#46).
- **One resolver for every metakernel argument** (#45). `KernelDB.resolve_metakernel()`
  turns a path, a registry filename, a versionless base name (with or without
  `.tm`) or the source URL into the tracked file, case-insensitively, and every
  command (`check`, `list`, `verify`, `coverage`, `update`, `rewrite`,
  `metakernels`, `resolve --metakernel`) goes through it. A name that matches
  nothing exits 1 with the `get` hint; a name that matches several tracked
  metakernels raises the new `AmbiguousMetakernel`, and the CLI lists them and
  exits 2. The first match is never picked silently. `rewrite` now accepts the
  same forms and offers the picker when the argument is omitted.
- **Pickers know whether they have a terminal** (#45). With no argument at a
  terminal every picker behaves as before. In a script, a notebook or a pipe
  (stdin not a terminal) the candidates are printed on stderr and the command
  exits 2 instead of blocking on input; stdout stays clean for the caller.

- **Poisoned supersession rows are reported** (#31). #29 made the state
  repairable but nothing said it existed: a user saw the same kernels
  re-download on every `update` with no hint why. `KernelDB.poisoned_superseded()`
  lists kernels present on disk yet flagged as superseded by content that
  exists in no location. `check` names them and exits 1 when any are found;
  `stats` shows the count, highlighted when non-zero. Both point at
  `scan <kernel_dir>` as the repair.

- **`import <mk-file>` tracks a metakernel that is already on disk** (#47).
  It indexes the entries, registers the kernels the file resolves to that
  exist on disk, and adds the registry row with no source URL. It makes no
  network request. `--mission` overrides the mission guessed from the path.
  The Python entry point is `KernelDB.import_metakernel()`.
- **`update` walks every tracked metakernel** (#47). It re-fetches each one
  from its source and shows what is missing. It is a dry run by default;
  `--execute` downloads and is the confirmation, so there is no
  per-metakernel prompt. Alias rows (symlinks) are skipped. A source that
  answers 403, 404 or 410, or one that cannot be reached, is noted in the
  summary table and the walk goes on. The Python entry point is
  `KernelDB.update_all()`; `get_metakernel()` and `update_metakernel()` gained
  a `dry_run` parameter for it.
- **`clean` removes what points at nothing, in three named classes** (#47):
  `--locations` (kernel locations whose file is gone, then kernel rows left
  with no location), `--symlinks` (dangling symlinks under each mission's
  download tree) and `--registry` (tracked metakernels whose source URL
  answers 403, 404 or 410, the only class that contacts the server;
  `--delete-files` also unlinks the `.tm`). Dry run by default, `--execute`
  removes. With no class flag the two local classes run, so a plain `clean`
  now also sweeps dangling symlinks.
- **`get <name>` re-fetches a tracked metakernel** (#47). When the argument
  names a tracked metakernel, `get` fetches it from its stored source URL,
  downloads what is missing and re-indexes, which is what `update <name>` did.
  A filename that is not tracked is still looked up on the configured mission's
  server.

- **Several kernel roots** (#48). `[storage]` in `config.toml` now holds
  `kernel_dirs`, a list in which no root is special. Every root is scanned,
  resolved against (`which`, `check`) and deduplicated across, so `dedup`
  links a kernel in one root to its identical twin in another. A file with only `kernel_dir` loads as
  a one-root list and is rewritten as `kernel_dirs` on the next save.
- **`config add-root <dir>` and `config remove-root <dir>`** edit the list
  (#48). `add-root` creates the directory and does not add a root twice;
  `remove-root` refuses the last root and leaves files and database rows alone.
  `skd config` lists the roots.
- **`scan` takes an optional directory** (#48). With none it scans every
  configured kernel root.
- **Where a download lands is derived, never configured.** `get` re-fetches
  a tracked metakernel into the root that holds it, puts a new metakernel
  into the one root that already holds its mission, and with one root uses
  that root. Only when several roots could take a new mission does it list
  them and ask at a terminal (exit 2 in a script); `--download-dir` names
  the root explicitly. `scan --archive` moves each file into its own root or
  its mission's root, settling every file before anything moves. `update`
  (the all-metakernels walk) and `update_all()` lose `--download-dir`, which
  would have forced metakernels from every root into one directory.
  `KernelDB.root_for(mission, mk_path)` is the one resolver and
  `AmbiguousKernelRoot` the exception. Before this, the first configured
  root was a "download target", which would have written a re-fetched
  second-root metakernel into the first root.
- **`import --unofficial` and the `official` column** (#48). A metakernel
  assembled locally, such as a subsetter's output or planetarypy's
  `archived_kernels.py`, can be marked as not published by an archive.
  `metakernel_registry` gains `official BOOLEAN DEFAULT TRUE`, added when an
  older database is first opened for writing; opened read-only before that
  (`ls`, `show`, `doctor`, `check`), every row reads as official. `ls` appends `unofficial` to the name and `show`
  prints `Official: no`. `RegistryRow`, `list_metakernels()` and
  `info_metakernel()` carry `official`, and
  `import_metakernel(path, mission=None, official=True)` sets it.
- **Python functions for the roots** (#48): `kernel_roots()`,
  `add_root(dir)` and `remove_root(dir)`, exported from the
  package, and `ensure_config(seed_root=...)`, which writes a first
  configuration with that root instead of prompting. An existing configuration
  is never changed by the seed. `Config(db_path, kernel_dirs)` holds the
  list; the single-root `kernel_dir` parameter and property are gone.
  `KernelDB(kernel_roots=...)` and `db.kernel_roots` carry the roots used to
  guess a mission, and `db.scan_roots()` scans every one.

### Changed

- **`verify` folded into `check`** (#46). `verify` stays as a hidden alias
  (`--deep` is `--hash`, `--strict` is ignored with a note) and its `--json`
  document now has the three-verdict shape. `check --full` is gone; the
  server comparison is `check --remote`, and `--hash` no longer needs it. The
  poisoned-row report moved from `check` to `doctor`, so `check` exits 1 for
  a missing kernel and nothing else. `KernelDB.check_metakernel()` prints
  nothing and no longer contacts the server; the newer-version notice is part
  of `--remote`, and `KernelDB.check_report()` returns the three verdicts as
  data.

- **`KernelDB.info_metakernel()` and `update_metakernel()` raise `MetakernelNotTracked`**
  for an unknown name instead of printing "not found" or raising a bare
  `LookupError`; the CLI maps that to exit 1 in one place (#45).

- **`mk --remove` no longer matches a bare prefix**; it takes the same forms as
  every other command, so a prefix matching several rows is reported instead of
  removing the first one (#45).

- **`skd --version` and `--help` start faster** (#26). `requests`, `duckdb`,
  `importlib.metadata` and Typer's rich error formatter are now imported
  where they are used instead of at module level, so invocations that open
  no database and touch no network no longer pay for them. On the
  reference machine `--version` went from 184 ms to 123 ms and `--help`
  from 187 ms to 141 ms. `spice_kernel_db.__version__` is resolved on
  first access; everything else in the public API is unchanged.

- **The verbs were renamed and regrouped** (#47). `--help` now shows four
  panels in order: acquire (`browse`, `get`, `update`), inspect (`ls`, `show`,
  `which`, `coverage`, `stats`, `check`, `doctor`), maintain (`scan`,
  `import`, `rewrite`, `rm`, `clean`, `dedup`, `reset`) and configure
  (`mission`, `config`). `browse`, `coverage`, `rewrite`, `dedup`, `mission`
  and `config` keep their names.
  - **`metakernels` and `mk` became `ls [mission]`**, the listing of tracked
    metakernels. The `--mission` option is now the optional argument.
  - **`list` and `metakernels <name>` became `show <mk>`**: the registry row
    (mission, source, acquired, local path) plus the kernels with type, size
    and status. `--type` filters the table. On a `.tm` that is not tracked it
    lists the kernels and says `skd import` tracks it.
  - **`resolve` and `aliases` became `which <kernel>`**. The first line is the
    local path. When the content is known under several filenames, the alias
    table and the on-disk locations follow. It accepts a filename or a SHA-256
    prefix. `--metakernel <mk>` resolves every kernel of a metakernel. With no
    argument at a terminal it offers a picker over the deduplicated kernels.
  - **`duplicates` was folded into `stats`**: the database statistics come
    first, then the duplicate kernels section.
  - **`metakernels --remove` became `rm <mk>`**. It removes the registry row
    and its entries; the file stays. With no argument at a terminal it offers
    a picker.
  - **`prune` became `clean`** with the classes named `--locations`,
    `--symlinks` (was `--orphan-symlinks`) and `--registry` (was
    `--metakernels`). The three classes can now be combined in one run.
  - **`update <name>` became `get <name>`**, and `update` with no argument
    became the walk over all tracked metakernels, a dry run unless
    `--execute` is given. `update` with an argument prints
    `note: 'update <name>' is now 'get <name>'` and runs `get`.
  - **`reset` moved from the configure panel to the maintain panel.** The
    command is unchanged.
  - **`scan` never prompts** (#47). A mission that is not configured and has
    no `.spice-server` marker no longer starts a setup dialog. `scan` prints
    the `skd mission add <NAME> --server-url <URL>` command instead, so it is
    safe in a script.
  - **`KernelDB.info_metakernel()` takes `kernel_type=None`** to limit the
    printed kernel table to one type (#47).

### Deprecated

- **The old verb names remain as hidden aliases and are removed in 1.0**
  (#47). Each prints `note: 'old' is now 'new'` on stderr, then runs the new
  command with the new command's options: `list` is `show`; `metakernels`
  and `mk` are `ls`, and with a name `show`, and with `--remove` `rm`;
  `resolve` and `aliases` are `which`; `duplicates` is `stats`; `prune` is
  `clean` (`--metakernels` and `--mk` are `--registry`, `--orphan-symlinks`
  is `--symlinks`, and a plain `prune` keeps its old meaning of locations
  only); `verify` is `check` (`--deep` is `--hash`); `update <name>` is
  `get <name>`.

### Fixed

- A re-scan of a directory holding a metakernel that `get` had fetched
  replaced its registry row, dropping the source URL and the acquisition
  time, so a later `update` reported it as added by scan with no source. A
  scan now writes a registry row only for a metakernel it sees for the first
  time; `get` and `import` still replace the row (found while removing the
  download target, 2026-11-21).
- **A tracked metakernel's mission comes from the registry, and `guess_mission`
  knows the kernel roots** (#43, #48). A metakernel in the default store
  (`~/.local/share/spice-kernel-db/kernels/JUICE/mk/x.tm`) got the mission
  `SPICE-KERNEL-DB`, the directory that holds the store, and `check` then
  reported `Cross-mission: 102 kernels`. `check`, `rewrite`, `coverage` and the
  server comparison now read a tracked metakernel's mission from its registry
  row. `guess_mission(filepath, roots=None)` takes the first directory below a
  configured root as the mission, classifies a file under a root but in no
  mission directory from its filename alone, and applies the old heuristic only
  outside every root. `scan` and `import` pass the configured roots. A `scan`
  that meets an already tracked metakernel keeps the mission and `official`
  flag of its row; `get` and `import` state them.
- **`doctor` lists a path registered under more than one hash, and `scan`
  repairs it** (#48). One file could carry two `locations` rows, such as a
  0-byte row from an interrupted download beside the real one, and `check`
  then reported `SIZE_MISMATCH` against the wrong row (`!= expected 0`).
  `KernelDB.doctor()` returns the paths as `conflicting_locations` and the CLI
  prints them; the exit code is unchanged. `register_file` used to supersede
  one stale row at a path. It now supersedes all of them, so a `scan` of the
  directory keeps the row that matches the file on disk.
- **`check` no longer reports `AMBIGUOUS` for a registered path whose filename
  exists elsewhere with other content** (#48). When an entry resolves to a path
  (or to the file its symlink leads to) that is a registered location, that
  row's size and hash are the expectation. Only an unregistered path falls back
  to the filename, where several active `kernels` rows are still `AMBIGUOUS`.
  Three different `naif0012.tls` across two stores no longer fail the check.
- **`verify` and `list` crashed on a registry filename that `check` accepted**
  (#41). Both handed the bare name to the parser and died with
  `FileNotFoundError`; they now resolve it like `check` does.

- **`get -v` no longer crashes** (#39). The verbose "Resolved URLs" listing
  in `get_metakernel()` read a name that did not exist, so every verbose
  `get` ended in a `NameError` after the kernel table. Found by ruff's
  undefined-name check; a test now exercises the branch.
- **Broad `except Exception` handlers no longer hide defects** (#33). 21
  handlers caught everything and reported something plausible; one had
  already turned a `TypeError` in `verify_against_server()` into "could not
  fetch". Each now names what the call site raises: `duckdb.IOException` for
  the connect retry, `duckdb.CatalogException` for the startup
  case-duplicate check, `OSError` / `http.client.HTTPException` on network
  paths, `requests.RequestException` for the size HEAD, `SpiceyError` around
  spiceypy. Two dead `except Exception: raise` lines are gone. The four that
  stay broad (two atomic-write cleanups, two transaction rollbacks) all
  re-raise and say so in a comment.

  Narrowing exposed what the issue predicted: 25 unit tests had been
  reaching the real network through the size lookup and `check`'s
  staleness probe, and the offline guard's exception was being swallowed.
  Those tests now mock both, the `remote_sizes` fixture patches the binding
  `db.py` actually uses, and the guard exception is a `BaseException` so no
  handler can hide it again.
- **The test suite can no longer overwrite the user's `config.toml`** (#28).
  `test_config_set` kept the real `save_config` away only by patching it by
  name; when the Typer port moved the import site the patch missed and
  `~/.config/spice-kernel-db/config.toml` was replaced with a test's tmp
  paths, breaking every later `skd` call. An autouse fixture now points
  `HOME`, `CONFIG_DIR` and `CONFIG_FILE` at an empty directory for every
  test, and a session guard fails the run if the real config changed anyway.

## [0.22.3] - 2026-10-26

### Fixed

- **A kernel marked superseded now recovers when its file is present** (#29).
  `superseded_by` had exactly one writer and it only ever SET the column, so
  the state was unrecoverable. Whenever anything wrote non-kernel content to a
  tracked path -- a pre-0.17.0 interrupted download, a Dropbox conflict copy,
  an editor -- the real kernel's hash was marked superseded by that junk.
  Restoring the file marked the junk superseded in turn, leaving *both* rows
  flagged, and `find_by_filename()` excludes superseded rows. So `resolve`
  reported "not found" for a byte-perfect file on disk,
  `_should_skip_download()` saw no `db_hash`, and every `update` re-downloaded
  the same kernel forever. Observed on a real install where `pck00011.tpc` and
  `earthstns_fx_201023.bsp` re-downloaded on every run.

  `register_file()` now clears the flag when the superseding content exists in
  **no live location**. The condition is narrow on purpose: a genuine upstream
  update whose newer file is on disk keeps its supersession, so `resolve` can
  never start handing back a real older release. Content that supersedes
  nothing findable was never a version, only damage.

  This makes **`scan` the repair path** for an already-damaged database: one
  pass over the kernel tree heals every poisoned row.

## [0.22.2] - 2026-10-26

### Fixed

- **The 0.22.1 sdist contained the 0.21.0 wheel and sdist.** A `git add -A` in
  the 0.22.1 bump swept in a scratch build directory named `dist_0210/`;
  `.gitignore` covered `dist/` but not a differently-named one, so 272 KB of a
  previous release's artefacts entered the repository, the `v0.22.1` tag and
  the sdist built from it. The files are gone and the ignore rule is now
  `dist*/`. 0.22.1 was never published to PyPI.

No code changes. Everything 0.22.1 described is in this release.

## [0.22.1] - 2026-10-26

### Changed

- Packaging and citation metadata only; no code changes.

- `pyproject.toml`'s `authors` field said just `Michael`, which is what PyPI
  would have shown as the author. It now names K.-Michael Aye.

- New `CITATION.cff`, which drives GitHub's "Cite this repository" button, and
  new `.zenodo.json`, which overrides the creators Zenodo otherwise infers from
  the repository's contributor statistics. Both carry ORCID
  0000-0002-4088-1928 in the form each format requires: CFF takes the full
  `https://orcid.org/` URL, Zenodo's API takes the bare identifier.

## [0.22.0] - 2026-10-26

### Changed

- **The CLI is built on Typer instead of argparse.** Every command, flag,
  default and exit code is unchanged (one exception below); what changed is
  the shape of the code and of `--help`. `cli.py` (2014 lines: one argparse definition block and a
  490-line `if args.command == ...` chain) is now the `cli/` package with one
  module per help panel: `browse.py` (browse, get, update), `inspect_cmds.py`
  (list, check, verify, coverage, metakernels, resolve, aliases, stats,
  duplicates), `transform.py` (scan, rewrite, dedup, prune) and
  `configure.py` (mission, config, reset), plus `prompts.py` for the shared
  interactive pickers. Each command is one typed function; adding a flag is
  adding a parameter.

  `--help` groups the commands into the same four panels the hand-written
  epilog listed, generated from the registrations rather than maintained by
  hand (the epilog had already missed `verify`). `-h` still works. New:
  `--install-completion` and `--show-completion` for shell completion.

  Usage errors (unknown command, bad option value) are worded by Click now
  rather than argparse; they still exit 2.

- **Abbreviated long options are no longer accepted.** argparse completed
  any unambiguous prefix, so `--miss JUICE`, `--exec` and `--arch` worked.
  Click does not; they now fail with exit 2 and name the full option
  (`No such option: --miss (Possible options: --mission)`). Spell options
  out in scripts and shell aliases.

### Fixed

- **"No locally acquired metakernels" crashed instead of printing.** Eleven
  call sites passed `stderr=True` to `rich.Console.print()`, which has no such
  argument, so every interactive picker that found nothing to pick (`check`,
  `list`, `verify`, `coverage`, `update`, `resolve`, `aliases`, `get` with no
  argument on an empty registry) died with a `TypeError`. They now write the
  hint to stderr as intended.

- The Keep a Changelog header and the `[Unreleased]` section, dropped by the
  0.21.0 release commit, are back.

## [0.21.0] - 2026-10-23

### Added

- **`check --full` compares each local kernel against the server** (#15).
  `check` only asked whether a file of each name existed, so a file holding
  the wrong content counted as present: on
  `juice_crema_5_2_v473_20260819_001.tm` it reported "Found locally: 102/102"
  while 10 differed from the server, one a 245 MB DSK present as 11 MB.

  Size is compared first, via one HEAD per kernel — a size mismatch already
  proves the files differ, which catches every case in the issue. `--hash`
  additionally compares sha256 for kernels whose size matched, downloading
  each, and `--spice` furnshes every local kernel and reports what SPICE
  cannot read. The command exits 1 when anything is wrong.

  New: `KernelDB.verify_against_server()`.

  Remote URLs are derived from the *remote* metakernel rather than the local
  one. `rewrite_metakernel()` replaces `PATH_VALUES` with absolute local
  paths, and `resolve_kernel_urls()` interprets them relative to the
  metakernel URL, so a rewritten `.tm` would otherwise produce URLs like
  `https://server/tmp/kernels/lsk/naif0012.tls`.

### Changed

- **The unit test suite no longer touches the network.** It already intended
  not to — the fixtures patch `urlopen` — but `query_remote_sizes` goes
  through a `requests` session, which that patch never covered, so a single
  test opened six real TLS connections to `naif.jpl.nasa.gov`. They failed,
  the failures were swallowed, and the test passed regardless. Blocking the
  sockets changed no assertion, so the connections carried no coverage, only
  ~0.66 s of handshake each and a dependency on JPL being reachable from CI.

  `tests/conftest.py` now blocks non-loopback connections for any test not
  marked `network`, and names the test that tried. Suite runtime 23.1 s to
  9.4 s.

- **Real network tests added** (`tests/test_network.py`), covering what was
  previously only mocked: `probe_url` against a genuine 404 and an unroutable
  address, the NASA and ESA directory listings against live `mod_autoindex`
  output, `query_remote_sizes`, and the ESA handshake fitting inside
  `PROBE_TIMEOUT`. Deselected by default; run with `pytest -m network`.


- The single-probe HEAD timeout rises from 5.0 s to 15.0 s. The old value sat
  below the p90 TLS handshake (5.44 s) that this project measured against ESA,
  so roughly one probe in ten could fail against a healthy server.

### Fixed

- **Every HTTP request now carries a timeout** (#12). `list_remote_metakernels`,
  `list_remote_missions`, `_fetch_metakernel` and `download_kernel` called
  `urlopen()` with none at all, so a stalled ESA socket could hang `browse`,
  `get` and `update` indefinitely. 0.20.0 had bounded only the size queries.

- **A slow server is no longer reported as a missing metakernel** (#10).
  `_head_ok` caught every exception and returned `False`, so a 404, a timeout
  and a connection failure were indistinguishable and `get` printed
  "Metakernel not found" for files that existed. `probe_url()` now classifies:
  an HTTP status is an answer (absent), anything that prevents getting a status
  is unreachable, and `get` says so and names the timeout instead.

- **`mission add <name>` no longer picks a server silently when the mission is
  on several** (#13). It returned the first match in `SPICE_SERVERS`, so
  `mission add JUICE` configured NASA's NAIF mirror although ESA publishes
  JUICE first and the mirror can lag. It now lists the candidates and exits 2,
  which is what the `--server-url` help text already promised.

- **Interactive prompts no longer traceback when stdin is not a terminal**
  (#14). `mission add` raised `EOFError` under CI, redirection or
  `ssh host skd mission add`. It now explains and exits 2, and every prompt
  goes through a wrapper: menus report EOF and exit, `[y/N]` confirmations
  treat EOF as no. The `db --delete` and `dedup --execute` confirmations were
  affected too, contrary to what #14 assumed, and are fixed here.
- **`check <name>.tm` no longer tracebacks for a metakernel that was never
  downloaded** (#11). The name went straight to the parser, which raised
  `FileNotFoundError`. A bare name is now resolved through
  `metakernel_registry` first, as `resolve` and `info` already did, and an
  unknown one prints one line naming the `get` command to run, then exits 1.
  New: `KernelDB.resolve_metakernel_path()` and `MetakernelNotTracked`.


- **`get` and `update` now honour `-v/--verbose`** (#4). The flag was parsed
  globally and forwarded by `scan` and `check`, but neither `get_metakernel()`
  nor `update_metakernel()` had the parameter, so it was silently dropped.
  Following `check`'s convention, verbose adds detail rather than removing it:
  `get` lists each resolved URL under the status table, `update` names each
  directory it re-scans. The status table stays unconditional because it
  precedes the download prompt.

- **`update --mission` help text matches the other verbs** (#3): "Override
  auto-detected mission name".

### Removed

- **The pre-0.19 database path is no longer opened automatically.** 0.19.x and
  0.20.x still used a database found only at `~/.spice_kernels.duckdb`, with a
  `FutureWarning` naming 0.21.0 as the cut-off. This is that release.

  Rather than silently creating an empty database beside a populated legacy
  one, which would look like data loss, `default_db_path()` now raises
  `LegacyDatabaseFound` naming both fixes: move the file, or run
  `spice-kernel-db config --setup`.

## [0.20.1] - 2026-09-19

### Fixed

- **`resolve_kernel` no longer returns a different filename than the one asked
  for** (#9). `find_by_filename` joins on `sha256`, so two byte-identical files
  under different names share one `kernels` row and either name matches both of
  their `locations` rows. The winner was whichever path the scanner walked last,
  so `resolve juice_crema_5_2.tm` could hand back
  `juice_crema_5_2_v473_20260819_001.tm`. A location actually named as requested
  now always wins.

  No caller could ever have loaded different data than it asked for: the join is
  on content, so every path returned was byte-identical to the file requested.
  What was wrong was the name, which matters for recording which file a run used.

  The content match is kept as the documented fallback — `jup365.bsp` resolving
  to a location named `jup365_19900101_20500101.bsp` when no file of the
  requested name is registered — and now adds a warning naming the file used.

## [0.20.0] - 2026-09-18

Released first as 0.19.1, then re-released as 0.20.0: the change adds a
runtime dependency, which is not a patch-level change. The code in the two
releases is the same, apart from the version numbers cited in comments and docs.

### Changed

- **Remote size queries reuse connections.** `query_remote_sizes` (behind
  `get` and `update`) opened a fresh TCP+TLS connection for every kernel, so a
  102-kernel metakernel paid 102 handshakes. It now keeps one `requests`
  session alive per worker thread, paying one handshake per thread instead.
  Measured on `juice_crema_5_2.tm` (102 kernels) against the ESA archive:
  135 s before, 17-31 s after, depending on how the server is feeling.

- **`requests>=2.31` is now a runtime dependency**, replacing `urllib` for the
  size queries.

### Fixed

- **Missing sizes no longer cause needless re-downloads.** A HEAD request that
  failed was swallowed and recorded as "size unknown", which showed the kernel
  as `unknown` in the table, left it out of the download total, and made
  `get` re-download a file that was already complete on disk. On the same
  102-kernel metakernel, 11 kernels hit this; with per-thread keep-alive plus
  two retries, all 102 sizes come back.

- **Size queries can no longer hang indefinitely.** They had no timeout, so one
  unresponsive connection blocked its worker for as long as the server held the
  socket open (70 s in one measured case). Connect and read timeouts are now
  15 s and 10 s, chosen from measured ESA handshake latency.

## [0.19.0] - 2026-09-14

### Removed

- **`Plans/` from git and from the sdist.** Design plans are local working notes;
  `Plans/` is now git-ignored and excluded from source distributions, so a
  release built from a working tree with draft plans in it can't publish them.

- **`mission add --use-planetarypy`, the `[planetarypy]` extra and the
  `planetarypy_bridge` module**, together with the registry's `planetarypy`
  flag and `registry.is_planetarypy_managed`. The delegation was a stub that
  never did anything: with the bundled registry empty the flag was a silent
  no-op, while the docs described it as working. For missions without a
  metakernel directory, planetarypy covers the need on its own:
  `plp spice fetch <mission> --start … --stop …` for a PDS-archive date range,
  and `plp spice spk <mission>` for a live mission's current trajectory.
  Automatic support stays tracked in #2.

### Added

- **`KernelDB.metakernels_covering(body_id, et=None, mission=None)`** — the
  tracked metakernels whose SPK kernels cover a body, optionally at a given
  ephemeris time, with the coverage windows. It prints nothing and writes
  nothing, so programs (planetarypy's `plp spicer --observer MPO`) can pick a
  metakernel from a `read_only=True` database.
- **`list_metakernels(show=False)`** returns the rows without printing the
  summary table.

### Changed

- **One default database path.** Without a config file, `KernelDB()` opened
  `~/.spice_kernels.duckdb`, while first-run setup and the docs used
  `~/.local/share/spice-kernel-db/kernels.duckdb`, so the library and the CLI
  could quietly work on different databases. Both now use the latter.

### Deprecated

- **The old `~/.spice_kernels.duckdb` default.** Through 0.20.x a database that
  exists only there is still opened, with a `FutureWarning` saying to move it
  or run `spice-kernel-db config --setup`. The lookup is removed in 0.21.0.

### Fixed

- **`update_metakernel()` also ignored the configured kernel directory** when
  called without `download_dir`, the same defect as `get_metakernel()` below.
- **The API docs said `read_only=True` works while another process writes.**
  DuckDB's file lock refuses that; the docs now say so.

- **Ctrl+C during a download left a partial `.<name>.<random>.tmp` file.**
  The cleanup only caught `Exception`, and `KeyboardInterrupt` is not one, so
  interrupting `get` stranded the half-written kernel next to its destination
  (one found at 167 MB). The temp file is now removed on any interruption.
- **`__version__` said 0.13.4 while the package was 0.18.0.** It was a
  hand-edited string that version bumps never touched; it now reads the
  installed package's metadata, the same source `--version` uses.
- **`KernelDB.get_metakernel()` ignored the configured kernel directory** when
  called from Python without `download_dir`, always writing under
  `~/.local/share/spice-kernel-db/kernels`. It now uses `kernel_dir` from the
  config, as the CLI already did.
- **The conda recipe shipped only the `spice-kernel-db` command**, not the
  short `skd` alias that `pyproject.toml` declares.
- **The mission-discovery tutorial linked an internal planning file** that is
  not part of the published docs.

## [0.18.0] - 2026-06-29

### Added

- **`(+N aliases)` annotation in kernel listings.** The `get`, `update`, and
  `list` commands now flag any deduplicated kernel inline in their kernel
  tables — e.g. `bc_mpo_hga_zero_…v02.bc (+7 aliases)` — so it's obvious at a
  glance which kernels share content with other filenames, with `aliases
  <name>` for the full trail. New `KernelDB.alias_counts_by_name()` helper
  (maps each filename to how many other names its content is known under).
  Names are annotated, never substituted, so you always see the name you
  asked for.

- **`aliases` with no argument is interactive.** Run `spice-kernel-db aliases`
  with no name/hash to get a picker over the deduplicated kernels (sorted
  most-aliased first), matching the interactive-selection behaviour of the
  other commands.

- **`aliases` on-disk listing shows a `Kind` column** — `real file`,
  `→ <target>` for a symlink, or `missing` — so you can see the physical
  layout of a deduplicated kernel (e.g. which copy a `dedup` run turned into a
  symlink). Long paths now fold instead of being ellipsized.

### Fixed

- **`aliases` now appears in the root `--help` listing** (under *inspect*). The
  command shipped in 0.17.0 but was missing from the curated command list.

### Changed

- **`kernel_aliases` is now a view derived from `locations`** instead of the
  standalone table introduced in 0.17.0. Alias names are exactly the distinct
  on-disk basenames each content hash appears under, so the trail is always
  consistent with the physical index with no separate bookkeeping or backfill
  (a name is, by design, forgotten once its file is pruned). The `aliases`
  command and `KernelDB.aliases()` are unchanged; existing databases convert
  the old table to the view automatically on first open.

## [0.17.0] - 2026-06-29

### Added

- **`aliases` command — follow the deduplication trail.** Content-addressed
  dedup stores one physical file per content hash under a single canonical
  name; other identical-content filenames previously vanished from the
  database (`register_file` resolved the symlink before recording the
  location, so only the target's name survived). A new `kernel_aliases`
  table now records *every* filename a hash has ever been registered under —
  including the as-referenced name when a dedup symlink is registered — and
  `spice-kernel-db aliases <name-or-hash>` prints the content hash, canonical
  name, every alias filename, and all on-disk locations. Look up by canonical
  name, any alias name, or a SHA-256 prefix. New `KernelDB.aliases()` and
  `KernelDB.alias_counts()` API methods. Existing databases are backfilled
  from their canonical kernel names on first open (additive, auto-migrating).

### Fixed

- **Downloads no longer corrupt deduplicated kernels (write-through-symlink
  bug).** `download_kernel` opened the destination with `open(dest, "wb")`,
  which follows a symlink. When content-addressed dedup had left a symlink at
  the destination (an alias name pointing at a shared canonical kernel),
  downloading a *now-diverged* kernel wrote its bytes straight through the link
  and overwrote the shared file; several aliases pointing at one inode and
  downloaded in parallel would clobber each other. The damage surfaced as
  `ValueError: Hash mismatch for <name>: computed X, expected Y` during
  `get`/`update` (the integrity check correctly refusing the corrupted file).
  Downloads now stream to a temp file in the same directory and `os.replace()`
  it into place atomically, so each download lands as its own independent real
  file and a stale dedup symlink is replaced rather than written through. A
  failed download also no longer clobbers a pre-existing file at the
  destination. See `docs/troubleshooting.qmd` for recovery on older versions.

## [0.16.0] - 2026-05-22

### Added

- **`get` auto-falls back to `former_versions/`.** When a metakernel
  filename is not present in the live `mk/` directory (HEAD 404),
  `spice-kernel-db get <name> --mission <M>` now transparently retries
  under `mk/former_versions/<name>` before failing. This makes older
  versioned metakernels (e.g. `juice_crema_2_0_ops_v200.tm`) directly
  reproducible without manual URL construction. Verified against JUICE
  on ESA's spiftp archive (where referenced kernels remain live in
  `kernels/{spk,fk,lsk,…}/` even after the `.tm` is rotated). On
  missions whose archive layout does not use `former_versions/`, the
  fallback costs one extra HEAD on the already-failing path.

- **`browse --archived`.** New flag on `spice-kernel-db browse` that
  targets the mission's `former_versions/` subdirectory instead of the
  live `mk/` listing. Useful for discovering which superseded versioned
  metakernels are still available for re-acquisition via `get`. Combines
  with `--sort` and `--show-versioned`.

- **`browse --filter SUBSTRING`.** Case-insensitive substring filter on
  metakernel filenames. Particularly useful with `--archived` for cutting
  a thousand-plus entry archive listing down to the handful of base
  names you care about. Mirrored on
  `KernelDB.browse_remote_metakernels(..., filter=...)`.

### Fixed

- **`mk --remove` no longer crashes with a read-only DB error.**
  `mk` is in the read-only command set so it can share the DB with a
  running writer, but the destructive `--remove` variant was inheriting
  the same mode and DuckDB raised `InvalidInputException` on the
  underlying `DELETE`. The CLI now flips to read-write when `--remove`
  is supplied.

- **Declining a `get` no longer leaves a half-acquired metakernel in
  the registry.** Previously, answering "no" at the
  `Download N missing kernels?` prompt still wrote the `.tm` to disk,
  inserted a row into `metakernel_registry`, indexed entries into
  `metakernel_entries`, and even printed "Metakernel ready" — even
  though the required kernels were never downloaded. The next
  `spice-kernel-db mk` listing then showed the broken metakernel with
  no indication that its dependencies were missing. The decline path
  now rolls back cleanly: a first-time `get` ends in no on-disk file
  and no DB rows; an `update`-style re-get of an existing metakernel
  preserves the prior content and registry row. The result dict
  carries `"aborted": True` so programmatic callers can detect it.

### Changed

- **`browse` header layout.** The URL of the directory being scanned now
  prints on its own indented line beneath the mission label instead of
  being squashed in parentheses and truncated to 60 chars. Full URLs
  remain readable regardless of terminal width.

- **`browse --archived` rendering is now flat.** Each archived
  metakernel is shown on its own row with its actual date and size,
  instead of being aggregated under a synthetic base-name row with a
  "Versions" count. The base-name grouping was originally designed for
  the live `mk/` view, where versioned snapshots are byte-identical
  named copies of the current file and the aggregation is honest. In
  the archive directory none of those preconditions hold — every file
  is a distinct historical state — so flat rendering reflects reality.
  Footer now reads `Total: N archived files | M locally acquired`.

## [0.15.0] - 2026-05-20

### Added

- **`browse --sort {name,date}`.** New flag on `spice-kernel-db browse`
  to order rows by the **Latest** remote modification date instead of
  alphabetically. `--sort date` sorts ascending, so the most recently
  updated metakernels appear at the bottom of the table — convenient
  for spotting fresh updates without scrolling. Mirrored on
  `KernelDB.browse_remote_metakernels(..., sort_by=...)`.

## [0.14.0] - 2026-05-13

### Added

- **Non-interactive `mission add`.** Positional mission name plus new flags
  let you add a mission without prompts:

  ```bash
  spice-kernel-db mission add MRO \
    --server-url https://naif.jpl.nasa.gov/pub/naif/ \
    --mk-dir-url https://naif.jpl.nasa.gov/pub/naif/MRO/kernels/mk/
  ```

  New options on `mission add`:
  - `--server-url <URL>` — archive server base URL (inferred from known
    servers when the mission is unambiguous).
  - `--mk-dir-url <URL>` — explicit metakernel directory URL. HEAD-checked,
    then stored as-is. Useful when you've located a metakernel directory
    on a PDS node or mission website that isn't on NAIF.
  - `--no-dedup` — disable deduplication for this mission.
  - `--use-planetarypy` — opt-in delegation flag (see below).

- **Curated mission registry (`mission_registry.toml`)** — extension point
  for verified alternate metakernel directory locations. Mission names map
  to candidate URL templates (`{server}` / `{m}` placeholders supported;
  absolute URLs accepted too) plus an optional `planetarypy = true` flag.
  The bundled file ships empty by design — an empirical NAIF survey found
  that the speculative patterns (`spice_kernels/mk/`, `data/spice/mk/`,
  etc.) you might guess from naming convention are not actually in use
  anywhere on NAIF. The registry grows only through verified
  contributions. The `mission add` flow consults it before falling back to
  the standard `kernels/mk/` probe.

- **Optional `[planetarypy]` extra** and `planetarypy_bridge` module.
  Most active NASA missions (MRO, MAVEN, JUNO, LRO, MARS2020, MSL, ORX,
  …) don't publish a mission-wide metakernel on NAIF — their kernels are
  served by PDS nodes, which the
  [planetarypy](https://github.com/michaelaye/planetarypy) library
  already manages. The bridge is the architectural hook for delegating to
  planetarypy when both (a) the registry marks a mission as managed by
  planetarypy and (b) the user passes `--use-planetarypy`. The
  current implementation is a stub that prints a notice and falls back
  to normal discovery; full delegation is tracked as a follow-up.

- **Public API additions:** `remote.discover_mk_url`,
  `remote.probe_mk_candidates`, `remote.DEFAULT_ALT_MK_PATHS`, the
  `registry` module (`MissionEntry`, `load_registry`,
  `registry_candidates`, `is_planetarypy_managed`), and the
  `planetarypy_bridge` module.

### Changed

- The interactive `mission add` flow now splits the mission list into
  "with default `kernels/mk/`" and "no default `mk/`". Typing the name of
  a "no default `mk/`" mission consults the curated registry and offers
  any hits as a numbered selection; the previous "not yet supported"
  message is gone.

### Notes for users

The empirical NAIF survey behind this release found only 8 of 76 real
missions ship a metakernel directory at the conventional path (and 7 of
those 8 are ESA-mirror entries). The remaining 68 NASA missions publish
individual per-type kernels but no curated `.tm` file. For those, your
real options are (a) point `--mk-dir-url` at a metakernel you've found
elsewhere (e.g., a PDS bundle), or (b) wait for the planetarypy bridge to
materialise. Synthesising a metakernel from per-type kernel listings is
sketched in `Plans/did-we-have-a-abstract-kite.md` (Tier 2) and is a
separate follow-up.

### Tests

- 232 → 254: `TestRegistry`, `TestProbeMkCandidates`, `TestDiscoverMkUrl`,
  `TestPlanetarypyBridge`, `TestMissionAddNoninteractive`. New fixture
  `tests/fixtures/mission_registry_min.toml`.

## [0.13.4] - 2026-05-12

### Fixed

- **`mk` / `list_metakernels` shows correct kernel count for alias rows.**
  When `get` creates an alias symlink (e.g. `juice_crema_5_2.tm` →
  `juice_crema_5_2_v470_20260415_001.tm`), the alias's `metakernel_registry`
  row used the symlink path, but `metakernel_entries` were stored under
  the resolved target path. The JOIN in `list_metakernels` returned
  `n_kernels=0` for the alias, and the content-fingerprint identity
  detection missed the relationship.

  `list_metakernels` now detects alias rows (mk_path is a symlink to
  another known mk_path) and inherits the target's entry count and
  fingerprint, so both rows display the same kernel count and one is
  annotated `↳ identical to <target>` — consistent with how real-file
  duplicates already render.

### Tests

- 230 → 232: `TestListMetakernelsAliasAware` (covers the symlink-alias
  inheritance and confirms non-alias symlinks aren't affected).

## [0.13.3] - 2026-05-12

### Added

- **`prune --orphan-symlinks`** (CLI) and `KernelDB.prune_orphan_symlinks()`
  (API) — walks each mission's download tree (derived from
  `metakernel_registry.mk_path`) and finds dangling symlinks whose
  target has disappeared. These accumulate over time as the upstream
  kernel store shifts or after default `prune` removes a location row
  (the symlinks pointing at that file aren't themselves in `locations`
  and so survive as junk). `--orphan-symlinks` is mutually exclusive
  with `--metakernels`; run them sequentially if you need both.

### Tests

- 226 → 230: `TestPruneOrphanSymlinks` (4 tests covering dry-run vs
  execute, healthy-symlink preservation, empty-registry early-out, and
  CLI mutual-exclusion).

## [0.13.2] - 2026-05-12

### Fixed

- **`prune --metakernels` now finds rows added via `scan`.** The 0.13.1
  implementation filtered the registry with `WHERE source_url IS NOT NULL`,
  which silently skipped every metakernel that had been scanned in from
  a local tree (the most common case — `scan_directory` writes
  `source_url=NULL`). It now derives a probe URL per row using the same
  fallback as `update_metakernel`: explicit `source_url` first, then
  `mission.mk_dir_url + filename`. Rows with neither — typically
  hand-rolled metakernels — are surfaced in the output as
  "no probeable URL" rather than silently ignored.

  Discovered in the wild: `update juice_crema_5_1_150lb_23_1_a3_2_v462_20260223_001.tm`
  correctly raised `MetakernelUnreachableError` (and pointed the user at
  `prune --metakernels`), but the subsequent prune run failed to list
  that very metakernel because it had been originally scanned in rather
  than `get`-acquired, so its `source_url` was NULL.

### Tests

- 224 → 226: `TestPruneMetakernelsNullSourceUrl` (2 tests covering the
  mk_dir_url-fallback path and the "no probeable URL" skip path).

## [0.13.1] - 2026-05-12

### Added

- **`MetakernelUnreachableError`** (new exception, exported from the
  top-level package) — raised by `KernelDB.update_metakernel()` when
  the remote returns HTTP 403/404/410. Attributes: `url`, `status`,
  `filename`. The CLI catches it and prints a rich red panel with
  recovery instructions instead of a raw stack trace; exit code is
  `2` (distinct from `1` for the generic `LookupError`) so scripts
  can detect the case.
- **`prune --metakernels` (CLI) and `KernelDB.prune_metakernels()`** —
  HEAD-probes every `source_url` in `metakernel_registry` and lists
  rows that return 403/404/410 (NAIF rotates old versioned snapshots
  into `former_versions/`, making the original URL permanently
  unreachable). `--execute` removes the rows; `--delete-files` also
  unlinks the on-disk `.tm` files. Transient errors (timeouts,
  DNS failures, 5xx) are never treated as dead — leaving a row in
  place is always safer than deleting on a network blip.

### Documentation

- New CLI subcommand entries for `verify` (shipped in 0.13.0 without
  docs — gap fixed) and `prune` (shipped in 0.11.0 without docs —
  gap fixed), plus the new `prune --metakernels` mode.
- New troubleshooting entries for "Metakernel unreachable / HTTP 404
  on update" and "`verify` reports unexpected statuses".
- New `docs/api.qmd` entries for `verify_metakernel`,
  `prune_metakernels`, and an Exceptions section covering both
  `ConcurrentModificationError` and `MetakernelUnreachableError`.
- New rule in `CLAUDE.md`: every user-visible change (new CLI
  command/flag, new public `KernelDB` method, new error class, new
  exit code) must land documentation in the same commit. Codifies
  why the 0.13.0 verify/prune doc gaps existed and won't again.

### Tests

- 224 tests (+8 over 0.13.0): `TestUpdateUnreachableMetakernel`
  (2), `TestPruneMetakernels` (5), `TestPruneMetakernelsCLI` (1).

## [0.13.0] - 2026-05-12

A wide-ranging audit-and-fix release driven by a parallel-agent
adversarial review of the architecture. Eight P0 findings (including a
remotely-triggered path-traversal write-anywhere primitive) and six P1
findings are closed. The new `verify` command lets you cross-check any
metakernel against the database. Test suite grows from 161 to 216.

See `Plans/2026-05-12-redteam-findings.md` for the full audit, data-
migration notes, and design questions for the (still-deferred)
per-metakernel dedup opt-out.

### Added

- **`verify` command** — `spice-kernel-db verify [<mk>]` deeply
  cross-checks a metakernel against the DB: traversal, dangling
  symlinks, size, sha256 (with `--deep`), ambiguous resolution, plus
  PATH_VALUES validity. `--strict` exits non-zero on any non-OK
  finding, `--json` emits machine-readable output, otherwise a rich
  table.
- **Streaming sha256 during download** — `download_kernel` returns
  the hash it computed while writing the bytes. `download_kernels_parallel`
  returns `(path, sha256)` tuples; both also accept an optional
  `expected_hash`/`expected_hashes` parameter that aborts the download
  on mismatch (foundation for future manifest-based integrity).
- **`canonicalize_mission()`** in `hashing` — single source of truth
  for mission-name casing. Real missions canonicalised uppercase;
  `generic` / `unknown` sentinels stay lowercase.
- **`ConcurrentModificationError`** exported from the package — raised
  when a `get` detects another writer mutated the DB during its
  network phase.
- **`kernels.superseded_by` column** — auto-migrated on open. Marks
  the old `kernels` row when the same path is re-registered with new
  content, so resolution skips superseded versions deterministically.

### Fixed

#### Security (P0)

- **Path-traversal write-anywhere via hostile metakernel (C1)** —
  `_link_existing_kernels` and the download-dest builder used
  `download_dir / mission / relpath` with no traversal check. A
  metakernel containing `$KERNELS/../../foo` could plant
  symlinks or HTTP-body bytes at arbitrary user-writable paths
  (`~/.ssh/authorized_keys` worst case). New `_safe_join` /
  `_validate_relpaths` helpers refuse the entire `get` on any
  escaping entry; `rewrite_metakernel`'s existing check is refactored
  onto the same helper.

#### Silent wrong-kernel-into-SPICE (P0)

- **Hash verification gate bypass (C2)** — `_link_existing_kernels`
  looked up the expected sha256 by the *requested* filename, which
  returns NULL whenever `resolve_kernel` falls back via path-suffix
  match (the documented "jup365.bsp ↔ jup365_19900101_20500101.bsp"
  case). Hash check is now keyed by the *resolved local path* (joined
  through `locations.abs_path`); a missing row is a hard skip with
  warning, not a silent pass.
- **Nondeterministic resolution on filename collisions (C3)** —
  multiple active `kernels` rows for the same filename are now
  deterministic (`ORDER BY mission, scanned_at DESC, abs_path`) and
  `find_by_filename` / `_find_by_path_suffix` filter out superseded
  rows. `verify` reports `AMBIGUOUS` when more than one active row
  remains.
- **Post-download hash trust (C4)** — `register_file` previously
  re-hashed the file from disk to determine its canonical sha256.
  Hashes are now computed during the download itself and plumbed
  through as `expected_hash`, closing the TOCTOU window and making
  manifest-based verification trivial to add.

#### DB integrity (P0)

- **Race-detection acted upon (C5)** — `_check_state_changed` raised
  the new `ConcurrentModificationError` (was previously discarded).
  `reacquire()` retries DuckDB lock contention with exponential
  backoff (~6.4 s max).
- **Transactional multi-statement ops (C6)** — `BEGIN/COMMIT/ROLLBACK`
  around `register_file` (multi-INSERT, possibly two `kernels` rows)
  and `index_metakernel` (DELETE + N INSERTs). A crash mid-op no
  longer leaves orphans.
- **Atomic file mutations (C7)** — new `_atomic_write_text` (in
  `parser.py`) and `_atomic_symlink` (in `db.py`) use the
  tmp+`os.replace` pattern. Applied to `write_metakernel`,
  `rewrite_metakernel`, and `_create_metakernel_alias`. A SPICE
  `furnsh` running concurrently with a rewrite no longer sees a
  zero-byte or torn `.tm` file.

#### Cross-platform (P0)

- **Case-insensitive filename queries (C8)** — `find_by_filename`,
  `_find_by_path_suffix`, `register_file`'s Issue-11 detection, and
  `verify_metakernel`'s kernel lookup all use `LOWER(filename) =
  LOWER(?)`. APFS/HFS+/NTFS and ext4 now behave the same — kernel
  identity is the sha256 anyway; casing is metadata.

#### Recoverable bugs (P1)

- **Dangling-symlink repair (H1)** — `_link_existing_kernels` no
  longer skips when `is_symlink()` is true but the target is gone.
  Dangling links are unlinked and recreated; `get` reports honest
  success.
- **Robust metakernel parser (H2)** — replaced the regex-based parser
  with a line-aware lexer that honors SPICE's `''` quote escape,
  balanced parens (including `)` inside strings), and accepts
  `\begindata`/`\begintext` markers only at line starts. Previously,
  a `\begindata` example *inside a comment block*, or any `)` in a
  kernel path, silently truncated `KERNELS_TO_LOAD` — leading SPICE
  to load fewer kernels than declared, with no error.
- **PATH_SYMBOL prefix collision (H3)** — substitutions now sort by
  descending symbol length, so `$KERNELS_DATA` is no longer clobbered
  by an earlier `$KERNELS` replacement. Applied in
  `ParsedMetakernel.resolve`, `kernel_relpaths`, and
  `resolve_kernel_urls`.
- **Mission case canonicalisation (H4)** — every storage boundary
  (`register_file`, `scan_directory`, `add_mission`, `get_metakernel`)
  funnels through `canonicalize_mission()`. Opening a legacy DB with
  e.g. both `JUICE` and `juice` rows emits a startup warning so the
  user knows to merge — we deliberately don't auto-merge because data
  ops should be explicit.
- **`task_info` keyed by full dest path (H5)** — a `.tm` with the same
  basename under two different relpaths no longer scrambles
  `source_url` attribution between the two `locations` rows.
- **Datetime-based staleness comparison (H6)** — the staleness check
  parses both timestamps to `datetime` instead of comparing 16-char
  string prefixes; sub-minute precision restored, and the previous
  off-by-one-minute spurious warnings are gone.

### Changed

- **`guess_mission` results are canonicalised** — path-derived
  candidates are run through `canonicalize_mission()` before return.
  E.g. `/data/generic_kernels/kernels/...` now yields
  `GENERIC_KERNELS` instead of the verbatim `generic_kernels`.
- **`download_kernel` return type** — now `(Path, sha256_hex)` instead
  of just `Path`. Internal callers updated; external code that
  depended on the path-only return needs to unpack.
- **`download_kernels_parallel` return type** — now
  `(list[(Path, sha256)], warnings)` instead of
  `(list[Path], warnings)`.
- **Test suite expanded from 161 to 216 tests.**

## [0.12.0] - 2026-05-11

### Added

- **Alias symlinks on `get`** — when the interactive picker groups versioned snapshots under a base name (e.g. `juice_crema_5_2.tm` covers `juice_crema_5_2_v470_20260415_001.tm`), `get` now creates a relative symlink at the alias name and registers a second `metakernel_registry` row so both names resolve. Also catches HTTP redirects via `resp.geturl()`. Refuses to clobber regular files at the alias path; replaces existing symlinks.
- **Interactive `resolve` picker** — running `spice-kernel-db resolve` with no arguments now opens a numbered table of tracked metakernels (filtered by `--mission` if given) and prints the selected `mk_path`, instead of exiting with a usage error.

## [0.11.1] - 2026-05-11

### Fixed

- **`resolve` finds tracked metakernels** — `spice-kernel-db resolve foo.tm` now returns the path of a `.tm` file acquired via `get` (previously returned "Not found" because `resolve_kernel` only consulted the `kernels`/`locations` tables and ignored `metakernel_registry`). Mission preference and cross-mission fallback warnings work the same as for regular kernels.

## [0.11.0] - 2026-03-26

### Added

- **`--version` flag** — `spice-kernel-db --version` now prints the installed version.
- **`skd` short alias** — `skd` is now a second entry point for `spice-kernel-db`, for quicker invocation.
- **No-args summary** — running `spice-kernel-db` (or `skd`) with no subcommand now shows locally acquired metakernels and a quick-start guide instead of just the help text.
- **`mk --remove` flag** — `spice-kernel-db mk --remove <name>` removes a metakernel from the registry and its entries. Does not delete files from disk.
- **`prune` command** — `spice-kernel-db prune` finds and removes stale DB entries for files that no longer exist on disk. Also cleans up orphaned kernel records with no remaining locations. Dry-run by default (`--execute` to apply).
- **`resolve --metakernel`** — batch-resolve all kernels in a `.tm` file, printing `filename\tpath` for each.
- **`config set/get`** — `config set db_path /new/path` and `config get db_path` for scripted, non-interactive configuration.
- **Global `-v/--verbose`** flag on the root parser, replacing per-command `-v` on `scan` and `check`.
- **Troubleshooting page** — `docs/troubleshooting.qmd` with 9 common issues and solutions.
- **Quick-start workflow** in the `--help` epilog: `mission add → browse → get → check`.
- **"See also" cross-references** in subcommand help text (check, list, resolve, mk, get, update, browse).
- **Pre-release review document** — `docs/review.qmd` captures the full CLI/API/docs audit.

### Changed

- **Deferred config loading** — `ensure_config()` is no longer called before argument parsing. `--help`, `--version`, and no-args invocation now work on a fresh install without triggering the interactive setup wizard.
- **`update_metakernel()` raises `LookupError`** instead of calling `sys.exit(1)`. The library layer (`db.py`) no longer calls `sys.exit()` — all exit decisions are made in the CLI layer (`cli.py`). This makes `KernelDB` safe to use as a Python API.
- **`_resolve_body_interactive()` returns `None`** on unknown bodies and invalid selections instead of calling `sys.exit(1)`.
- **`browse` (no args)** now picks a mission interactively and browses its remote metakernels, instead of duplicating the `mission list` table.
- **`rewrite -o` is now optional** — defaults to `<stem>_local.tm` when omitted.
- **`coverage` positional renamed** from `body_id` to `body` with clearer help text.
- **`dedup --execute` now prompts** for confirmation (shows dry-run preview first). Use `-y` to skip.
- **`--mission` help text standardized** — "Override" for commands that set the mission, "Filter" for listing commands, "Preferred mission" for resolution commands.
- **`get` help text clarified** — explains that filenames require a configured mission.
- Development Status classifier upgraded from Alpha to Beta.
- Test suite expanded from 136 to 157 tests.

### Fixed

- **Corrupt config handling** — `load_config()` now catches `TOMLDecodeError` with a friendly error message instead of a raw traceback.
- **`browse` network error** — catches `URLError` (network unreachable) with "Could not connect to server" message.
- **`coverage` ImportError** — now caught around body resolution too, not just the coverage analysis call.
- **Documentation overhaul** — removed all references to removed fuzzy filename matching from design.qmd, api.qmd, and CLAUDE.md. Updated API signatures for `scan_directory`, `register_file`, `get_metakernel`, `check_metakernel`, `browse_remote_metakernels`, and `KernelDB` constructor. Added missing `update_metakernel` API docs. Fixed Python version requirement in README (3.11, not 3.10). Updated Quarto site description. Added `kernel_coverage` table to schema docs. Updated usage.qmd browse output format. Added `list` command to usage guide.

## [0.10.1] - 2026-03-20

### Fixed

- **Dedup flag now enforced** — `_link_existing_kernels()` in `get_metakernel()` now checks the per-mission `dedup` setting before creating symlinks. Previously the dedup flag was ignored, and symlinks were created unconditionally for all missions.
- **Corrected warning text** — warnings in `get_metakernel()` and `update_metakernel()` now accurately describe the operation being performed.

## [0.10.0] - 2026-03-20

### ⚠️ CRITICAL UPDATE — Data Corruption Bug

**All users should update immediately.** Versions prior to 0.10.0 contained a
fuzzy filename matching algorithm in `resolve_kernel()` that could silently
create symlinks between completely different SPICE kernel files. This caused
**silent scientific data corruption** — SPICE loaded valid but *wrong* kernel
data (e.g., a different mission trajectory), producing plausible but incorrect
results with no error messages.

**Who is affected:** All users who used `get` or `update` are affected,
regardless of the per-mission dedup setting — the symlink creation code
(`_link_existing_kernels`) did **not** honor the `dedup` flag and ran
unconditionally. The fuzzy match could link to the wrong file when kernel
filenames shared a common prefix (e.g., all JUICE kernels start with `juice_`).
Users who only used `scan` and `resolve` are **not affected**. v0.10.0 also
fixes the dedup flag being ignored, so `dedup=False` missions now download
all kernels fresh without symlinks.

**Impact:** Any kernel directory managed by `spice-kernel-db` prior to 0.10.0
may contain corrupted symlinks. After updating, run:

```bash
# 1. Remove all symlinks (they may point to wrong kernels)
find /path/to/your/kernels -type l -delete
# 2. Re-download missing kernels
spice-kernel-db update
# 3. Verify all kernels load correctly
spice-kernel-db check <your-metakernel.tm>
```

### Security

- **CRITICAL: Path traversal via metakernel PATH_VALUES** — `get_metakernel()` and `update_metakernel()` now validate that resolved PATH_VALUES stay within the download directory. Malicious metakernels with paths like `/../../../tmp/evil` are rejected with a `ValueError`. New `_validate_path_values()` helper.
- **CRITICAL: Size-only skip check for existing files** — Step 7 of `get_metakernel()` now verifies SHA-256 hash in addition to file size before skipping a download. A file with correct size but wrong content is no longer silently accepted. New `_should_skip_download()` helper.
- **CRITICAL: Symlink creation without hash validation** — `_link_existing_kernels()` now computes the SHA-256 of the resolved file and verifies it matches the database record before creating a symlink. Mismatched files are skipped with a warning.
- **CRITICAL: No partial download detection** — `download_kernel()` now tracks bytes written vs the `Content-Length` header. Incomplete downloads raise `IOError` and the partial file is deleted. Zero-byte downloads are also rejected.
- **HIGH: Race condition — DB state change during download** — After each `release()`/`reacquire()` cycle in `get_metakernel()`, kernel records are compared to a pre-release snapshot. A warning is logged if another process modified the database during the lock release.
- **HIGH: Symlink creation errors silently ignored** — `_link_existing_kernels()` now wraps `symlink_to()` in `try/except OSError`. Failed symlinks log a warning and do not increment the link counter.
- **HIGH: No pre-registration hash verification** — `register_file()` accepts an optional `expected_hash` parameter. When provided, the computed hash is verified before storing. Raises `ValueError` on mismatch.
- **MEDIUM: Broad except Exception masks real errors** — `scan_directory()` now catches `OSError` specifically (excluding `PermissionError`) and re-raises unexpected exceptions. Error count is reported at the end of the scan.
- **MEDIUM: Path traversal in rewrite_metakernel** — `rewrite_metakernel()` now validates that each resolved link path stays within `link_root`. Paths that escape are skipped with a warning.
- **MEDIUM: Thread pool download failures — no severity distinction** — `download_kernels_parallel()` now classifies exceptions by severity: `[FATAL]` for HTTP 403/404, `[RETRIABLE]` for HTTP 5xx and network errors, `[ERROR]` for disk/IO problems.
- **MEDIUM: Same filename, different hash silently ignored** — `register_file()` now detects when a filename already exists with a different hash and inserts a new record for the updated content. The old hash record is preserved for history. A warning is logged about the version change.

### Added

- **`list` command** — `spice-kernel-db list [metakernel]` lists all kernels in a metakernel, grouped by type. Supports `--type` filter. Without arguments, shows a picker from registered metakernels.
- **`--force` flag** for `get` and `update` — re-downloads all kernels regardless of what's on disk, skipping DB lookups and remote size queries for faster startup.
- **DB lock release during downloads** — the DuckDB connection is released during network I/O (size queries and file downloads), allowing other processes to run read-only commands (`resolve`, `list`, `check`, `stats`) while a download is in progress.
- **Read-only DB mode** — read-only commands now open the database in read-only mode for better concurrent access.
- **Post-update rescan** — `update` now automatically rescans the kernel directories referenced by the metakernel's PATH_VALUES, so newly downloaded kernels are immediately indexed without manual `scan`.
- **Resolve failure hint** — `resolve` now suggests running `scan` when a kernel is not found.

### Removed

- **Fuzzy filename matching** — the `_find_by_filename_any_alias()` method has been removed entirely. `resolve_kernel()` now uses exact filename match and path-suffix match only. This eliminates the class of bugs where unrelated kernels with similar name prefixes were incorrectly linked.

### Changed

- Test suite expanded from 114 to 136 tests.
- Warning messages in `resolve_kernel()` now correctly say "matched by filename prefix" instead of the misleading "matched by hash".

## [0.9.1] - 2026-02-20

### Added

- Conda package on anaconda.org/michaelaye — `conda install -c michaelaye spice-kernel-db`.
- `conda/meta.yaml` recipe committed to repo for reproducible builds.
- Conda install instructions in README and docs.
- Full release pipeline documented in CLAUDE.md (PyPI + GitHub release + conda + anaconda upload).

## [0.9.0] - 2026-02-20

### Added

- `update` command — re-fetch a metakernel from its source URL and download new/missing kernels. Resolves the URL from the metakernel registry so you don't have to remember it.
- `mk` alias for `metakernels` command.
- `browse` 3-state local indicator: `yes` (up to date), `outdated` (remote newer than acquired), `no` (not acquired). Prints a hint when outdated metakernels are found.
- `check` remote staleness notice — queries the remote server and prints a notice when a newer version is available (read-only, no automatic download).
- `check -v` / `--verbose` flag for full per-file warnings. Default output now shows a compact summary (dedup count, cross-mission count) instead of flooding with per-file lines.
- Categorized `--help` output — subcommands grouped into browse & acquire, inspect, transform, and configure sections with color-coded command names.
- Interactive mission picker — `get` and `browse` without `--mission` now show a numbered mission table instead of an error when multiple missions are configured.

### Changed

- `get` output uses `rich.Panel` for summary and result sections instead of scattered `print` calls.
- `browse` without arguments uses `rich.Table` for the mission listing.
- Interactive selectors (`get`, `check`, `update`, `coverage`) use styled `console.print` throughout for consistent formatting.
- CLI docs (`docs/cli.qmd`) updated for all new features.

## [0.8.1] - 2026-02-19

### Fixed

- Fuzzy kernel resolution no longer matches across file types. Previously, searching for a `.bsp` file could match a `.tm` metakernel with the same name prefix (e.g. `juice_crema_5_1_150lb_23_1_a3_2_v01.bsp` resolved to `juice_crema_5_1_150lb_23_1_a3_2.tm`). This caused `coverage` to feed a text metakernel to SpiceyPy's `spkcov` as if it were a binary SPK, triggering `SPICE(INVALIDARCHITECTURE)`. The fuzzy query now filters by file extension (case-insensitive), so `.bsp` queries only match `.bsp` files.

## [0.8.0] - 2026-02-19

### Added

- `coverage` CLI command and `coverage_metakernel()` API for checking SPK body coverage in metakernels. Uses SpiceyPy's `spkcov` to report which SPK files contain data for a given NAIF body, including gap detection.
- `kernel_coverage` database table caching body coverage intervals per kernel (content-addressed by SHA-256, reusable across sessions).
- Body name resolution — `coverage` accepts ASCII names like `Earth` or `3i/atlas` in addition to numeric NAIF IDs. Ambiguous names (e.g. "earth" → body center vs barycenter) prompt for disambiguation.
- `NAIF_BODIES` lookup table with 30+ common solar system bodies.
- `store_coverage()` and `query_coverage()` API methods for persisting and querying coverage data.
- SpiceyPy as optional dependency: `pip install spice-kernel-db[spice]`
- Coverage documentation page (`docs/coverage.qmd`)
- Interactive metakernel selection for `check` and `coverage` commands — omit the metakernel argument to pick from locally acquired metakernels, with hints to `browse`/`get` when none are available.

### Changed

- Quarto documentation theme: sandstone (light) + superhero (dark) with dark-mode table styling.
- `check` metakernel argument is now optional (interactive selection when omitted).
- CLI helpers refactored: `_require_metakernel()` and `_resolve_body_interactive()` extracted to avoid code duplication.
- Coverage time display uses compact `YYYY-MON-DD HR:MN` format instead of fractional seconds.
- Coverage table Kernel column uses `no_wrap` for full filename visibility.
- Coverage table error messages truncated to key SPICE error instead of full traceback.
- Test suite expanded from 95 to 114 tests.

## [0.7.1] - 2026-02-09

### Fixed

- `KernelDB()` now reads the configured database path from `config.toml` instead of defaulting to a hardcoded `~/.spice_kernels.duckdb`. Previously the Python API connected to a different database than the CLI, causing `list_metakernels()` to return empty results.
- `get_metakernel` now writes absolute `PATH_VALUES` in saved `.tm` files. SPICE resolves paths relative to the current working directory, not the metakernel file location, so the original relative `'..'` only worked if you happened to `cd` into the `mk/` directory. Metakernels now work with `spice.furnsh()` from any directory.

## [0.7.0] - 2026-02-09

### Changed

- `mission add` now probes each mission for a `kernels/mk/` directory before listing, using parallel HEAD requests. Missions without metakernels are shown separately as "not yet supported" with a reference to [#2](https://github.com/michaelaye/spice-kernel-db/issues/2). This avoids configuring missions that cannot actually be browsed or downloaded.
- Metakernel file matching is now case-insensitive on the `.tm` extension — ESA missions like MEX that use uppercase `.TM` filenames are now correctly parsed, including version tag extraction (e.g. `_V324_20260206_002.TM`).
- `base_name` for versioned metakernels now preserves the original extension case instead of forcing lowercase `.tm`.
- Test suite expanded from 92 to 95 tests.

## [0.6.0] - 2026-02-08

### Added

- Interactive metakernel selection for `get` — run without arguments to pick from a numbered menu
- `rich` library for all output formatting (tables, panels, progress bars)
- Dependency roadmap section in design docs

### Changed

- Replaced `tqdm` with `rich.progress` for download and query progress bars
- Converted all 8 manual f-string tables to `rich.Table` / `rich.Panel`
- `mission remove` now uses case-insensitive prefix matching (consistent with other commands)
- `metakernels --mission` filter now uses case-insensitive prefix matching
- `browse` local status query now matches mission names case-insensitively
- Test suite expanded from 89 to 92 tests

### Fixed

- `mission remove mro` no longer fails when the stored name is `MRO`
- `metakernels --mission bepi` no longer returns empty when stored as `BEPICOLOMBO`

## [0.5.0] - 2026-02-06

### Added

- Multi-server support: `mission add` interactive setup for NASA NAIF and ESA SPICE servers
- `mission list` and `mission remove` commands for managing configured missions
- Per-mission deduplication control via `missions` table `dedup` column
- Case-insensitive prefix matching for mission names (e.g. `bepi` matches `BEPICOLOMBO`)
- `.spice-server` marker files written during `get` for automatic mission detection on scan
- `scan` now auto-detects unconfigured missions and prompts for server selection
- `scan` indexes `.tm` files into `metakernel_registry` automatically
- Symlinks for "in db" kernels after `get` so metakernels work immediately
- Skip already-downloaded files during `get` (size-based comparison)
- Byte-level download progress bar with `tqdm` for detailed feedback
- ESA SPICE server HTML parsing (table-based Apache directory listings)
- Mission auto-detection from `MISSION/<kernel_type>/` directory layout (no `kernels/` required)
- Hero SVG redesigned as three-panel Browse → Get → Use workflow

### Changed

- Renamed `acquire` CLI command to `get` (shorter, less ambiguous)
- Renamed `acquire_metakernel()` API to `get_metakernel()`
- `get_metakernel()` resolves abbreviated mission names to canonical form before storing
- `scan_directory()` returns `(count, missions_found)` tuple
- Removed backward-compatibility code (`list_known_mk_dirs`, fallback lookups)
- `--show-versioned` hint updated to explain versioned snapshot metakernels
- Metakernel auto-adaptation is now the default (not optional rewrite step)
- Test suite expanded from 62 to 89 tests

### Fixed

- ESA server directory listings now parsed correctly (both NASA and ESA HTML formats)
- ESA `.tm` file listings parsed correctly (table-based format)
- Mission detection for directories without `kernels/` subdirectory (e.g. `BEPICOLOMBO/ck/`)

## [0.4.0] - 2026-02-06

### Added

- `browse` CLI command to scan remote NAIF `mk/` directories, grouping
  metakernels by base name and showing version counts and local status
- `browse` without arguments lists known `mk/` directory URLs from prior acquires
- `browse` accepts mission names (e.g. `browse JUICE`) in addition to full URLs
- `--show-versioned` flag on `browse` to display individual versioned snapshots
- `acquire` now accepts filenames (e.g. `acquire juice_ops.tm`) resolving via
  known `mk/` directories, with `--mission` for disambiguation
- `list_known_mk_dirs()` API for querying previously seen remote directories
- `browse_remote_metakernels()` API with compact and expanded display modes
- `list_remote_metakernels()` and `RemoteMetakernel` dataclass for parsing
  Apache directory listings
- `tqdm` dependency for progress bars during parallel downloads and size queries
- `download_kernels_parallel()` for concurrent kernel downloads with progress

### Changed

- Parallel downloads use `tqdm.contrib.concurrent.thread_map` instead of
  manual `ThreadPoolExecutor` loops
- Removed redundant "Available" column from `metakernels` listing (acquired
  metakernels always have all kernels downloaded)
- `info_metakernel()` uses `resolve_kernel()` for consistent availability checks
- Test suite expanded from 49 to 62 tests

## [0.3.0] - 2026-02-06

### Added

- `metakernels` CLI command and `list_metakernels()` / `info_metakernel()` API
  for listing tracked metakernels with kernel counts and per-kernel status
- `metakernel_registry` DB table tracking acquired metakernel files (mission,
  source URL, local path, acquisition timestamp)
- `acquire` now saves the `.tm` file to disk and registers it in the database
- `config` CLI command to show current settings or re-run interactive setup
- `reset` CLI command to delete the database (kernel files are preserved)
- `--archive` flag on `scan` to move kernels into the configured archive
  directory and leave symlinks at original locations
- `show_config()` helper in config module

### Changed

- Renamed `metakernels` DB table to `metakernel_entries` for clarity (the table
  stores individual kernel entries within a metakernel, not metakernels themselves)
- `reset` and `config` commands run without opening a DB connection
- Test suite expanded from 36 to 49 tests

## [0.2.0] - 2026-02-06

### Added

- `acquire` CLI command and `acquire_metakernel()` API for fetching remote
  metakernels, displaying a status table, and downloading missing kernels
- First-run interactive configuration saved to
  `~/.config/spice-kernel-db/config.toml`
- `parse_metakernel_text()` for parsing metakernels from string content
  (e.g. fetched from URLs)
- `remote.py` module with URL resolution, parallel HTTP HEAD size queries,
  and kernel download (stdlib only, no new dependencies)
- GitHub Actions workflow for deploying Quarto documentation to GitHub Pages

### Changed

- CLI now uses configured defaults from `config.toml` instead of hardcoded
  `~/.spice_kernels.duckdb`

## [0.1.0] - 2026-02-05

### Added

- Content-addressed SPICE kernel database backed by DuckDB
- SHA-256 hashing for deduplication across missions
- Mission-aware kernel resolution with fuzzy filename matching
- Metakernel parser with `PATH_VALUES`, `PATH_SYMBOLS`, `KERNELS_TO_LOAD`
  extraction
- Metakernel rewriting with symlink tree strategy (minimal edits, only
  `PATH_VALUES` changed)
- Deduplication with symlinks (dry-run by default)
- CLI commands: `scan`, `stats`, `duplicates`, `check`, `rewrite`, `dedup`,
  `resolve`
- Quarto documentation site (motivation, design, usage guide, CLI and API
  reference)
- Comprehensive test suite (30 tests)

[Unreleased]: https://github.com/michaelaye/spice-kernel-db/compare/v0.34.0...HEAD
[0.34.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.30.1...v0.31.0
[0.30.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.30.0...v0.30.1
[0.30.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.22.3...v0.30.0
[0.22.3]: https://github.com/michaelaye/spice-kernel-db/compare/v0.22.2...v0.22.3
[0.22.2]: https://github.com/michaelaye/spice-kernel-db/compare/v0.22.1...v0.22.2
[0.22.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.22.0...v0.22.1
[0.22.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.20.1...v0.21.0
[0.20.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.20.0...v0.20.1
[0.20.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.19.0...v0.20.0
[0.19.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.13.4...v0.14.0
[0.13.4]: https://github.com/michaelaye/spice-kernel-db/compare/v0.13.3...v0.13.4
[0.13.3]: https://github.com/michaelaye/spice-kernel-db/compare/v0.13.2...v0.13.3
[0.13.2]: https://github.com/michaelaye/spice-kernel-db/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.10.1...v0.11.0
[0.10.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/michaelaye/spice-kernel-db/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/michaelaye/spice-kernel-db/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/michaelaye/spice-kernel-db/releases/tag/v0.1.0
