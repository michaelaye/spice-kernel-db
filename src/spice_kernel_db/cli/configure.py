"""Configuration commands: mission add/list/remove, config, reset."""

from __future__ import annotations

import http.client
import json
import sys
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.table import Table

from spice_kernel_db.progname import prog
from spice_kernel_db import config as config_mod
from spice_kernel_db import registry
from spice_kernel_db.config import (
    CONFIG_FILE,
    DEFAULT_DB_PATH,
    DEFAULT_KERNEL_DIR,
    Config,
    add_root,
    remove_root,
    write_first_config,
)
from spice_kernel_db.db import KernelDB
from spice_kernel_db.remote import (
    PREFERRED_SERVER,
    SPICE_SERVERS,
    check_mk_availability,
    discover_mk_url,
    list_remote_missions,
    probe_mk_candidates,
    known_missions,
    server_label_for,
)

from ._app import CONFIGURE, MAINTAIN, app, open_db, state
from .prompts import _ask, _confirm, _require_interactive, console

mission_app = typer.Typer()
app.add_typer(mission_app, name="mission", rich_help_panel=CONFIGURE,
              help="Manage configured missions")


@mission_app.callback(invoke_without_command=True)
def _mission(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        names = ",".join(ctx.command.commands)
        print(f"Usage: {prog()} mission {{{names}}}")


# The known servers by key (NASA, ESA), built from SPICE_SERVERS so the two never drift (#34).
ServerName = Enum("ServerName", {key: key for key in SPICE_SERVERS}, type=str)


@mission_app.command("add", epilog="See also: mission list, browse",
                     help="Add a new mission (interactive when no arguments)")
def mission_add(
    ctx: typer.Context,
    name: Annotated[Optional[str], typer.Argument(
        help="Mission name. When given, the prompts are skipped.")] = None,
    server: Annotated[Optional[ServerName], typer.Option(
        "--server", case_sensitive=False,
        help="A known server by name; the short form of --server-url.")] = None,
    server_url: Annotated[Optional[str], typer.Option(
        "--server-url",
        help="Archive server base URL. Required with positional name unless "
             "the name is unambiguous on a known server.")] = None,
    mk_dir_url: Annotated[Optional[str], typer.Option(
        "--mk-dir-url",
        help="Override the metakernel directory URL (bypasses auto-discovery).")] = None,
    no_dedup: Annotated[bool, typer.Option(
        "--no-dedup", help="Disable deduplication for this mission.")] = False,
) -> None:
    if server is not None:
        if server_url is not None:
            print("mission add: pass --server or --server-url, not both.", file=sys.stderr)
            sys.exit(2)
        server_url = SPICE_SERVERS[server.value]
    with open_db(ctx) as db:
        if mk_dir_url or name:
            _mission_add_noninteractive(db, name, server_url, mk_dir_url, no_dedup)
        else:
            _mission_add_interactive(db, no_dedup)


@app.command("missions", rich_help_panel=CONFIGURE, epilog="See also: mission list, browse, mission add",
             help="Missions on the known servers and where their metakernels come from "
                  "(the server's mk/ directory or a PDS archive bundle); configured ones marked")
def missions(
    ctx: typer.Context,
    server: Annotated[Optional[ServerName], typer.Option(
        "--server", case_sensitive=False, help="Only this server")] = None,
    all_: Annotated[bool, typer.Option(
        "--all", help="Also list directories with no known metakernels")] = False,
    json_: Annotated[bool, typer.Option(
        "--json", help="Emit the rows as JSON")] = False,
) -> None:
    servers = {server.value: SPICE_SERVERS[server.value]} if server else None
    rows = known_missions(servers, console=None if json_ else console)
    with open_db(ctx, read_only=True) as db:
        configured = {(m["name"].lower(), server_label_for(m["server_url"]))
                      for m in db.list_missions()}
    for row in rows:
        row["configured"] = ((row["mission"] or "").lower(), row["server"]) in configured
    shown = [r for r in rows if r["error"] or all_ or r["source"]]
    if json_:
        print(json.dumps(shown, indent=2))
        return
    label = {"mk": "mk/", "registry": "PDS archive (registry)", None: "none known"}
    table = Table(title="Missions with metakernels" if not all_ else "Missions on the known servers")
    table.add_column("Mission")
    table.add_column("Server")
    table.add_column("Metakernels from")
    table.add_column("Configured", justify="center")
    for row in shown:
        if row["error"]:
            table.add_row("[red]—[/red]", row["server"], f"[red]{row['error']}[/red]", "")
            continue
        table.add_row(row["mission"], row["server"], label[row["source"]],
                      "✓" if row["configured"] else "")
    console.print(table)
    n = sum(1 for r in shown if r["source"])
    console.print(f"{n} missions with metakernels. browse <mission> lists them; "
                  "configured missions: mission list.")


@mission_app.command("list", epilog="See also: mission add, ls",
                     help="List configured missions")
def mission_list(ctx: typer.Context) -> None:
    with open_db(ctx) as db:
        missions = db.list_missions()
    if not missions:
        print("No configured missions.")
        print(f"Use '{prog()} mission add' to set one up.")
        return
    table = Table(title="Configured missions")
    table.add_column("Mission")
    table.add_column("Server")
    table.add_column("Dedup")
    table.add_column("mk/ URL")
    for m in missions:
        dedup_str = "yes" if m["dedup"] else "no"
        table.add_row(m["name"], m["server_label"], dedup_str, m["mk_dir_url"])
    console.print(table)


@mission_app.command("remove", epilog="See also: mission list, rm",
                     help="Remove a mission")
def mission_remove(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Mission name to remove")],
) -> None:
    with open_db(ctx) as db:
        if db.remove_mission(name):
            print(f"Mission '{name}' removed.")
        else:
            print(f"Mission '{name}' not found.", file=sys.stderr)


def _setup_interactive() -> Config:
    """First-run setup: ask for the two paths, create them, write the file.

    Behind the terminal gate like every other prompt (#14): a script or CI
    step with no config gets exit 2 and the two ways to write one.
    """
    _require_interactive(
        "First-run setup",
        hint=f"Run {prog()} config --setup at a terminal, or call "
             "spice_kernel_db.ensure_config(seed_root=<dir>) from Python.",
    )
    print("spice-kernel-db: First-time setup\n")
    db_path = _ask(f"  Database location [{DEFAULT_DB_PATH}]: ").strip() or DEFAULT_DB_PATH
    kernel_dir = (
        _ask(f"  Kernel storage directory [{DEFAULT_KERNEL_DIR}]: ").strip()
        or DEFAULT_KERNEL_DIR
    )
    cfg = write_first_config(db_path, kernel_dir)
    print(f"\n  Config saved to {CONFIG_FILE}")
    return cfg


def ensure_config_or_setup() -> Config:
    """The CLI's config loader: the file, or first-run setup when there is none."""
    # Through the module: tests and embedding code patch ``config.load_config``.
    return config_mod.load_config() or _setup_interactive()


def _show_config(cfg: Config) -> None:
    print("\nspice-kernel-db configuration\n")
    print(f"  Config file:   {CONFIG_FILE}")
    print(f"  Database:      {cfg.db_path}")
    for i, root in enumerate(cfg.kernel_dirs):
        label = "Kernel roots:  " if i == 0 else "               "
        print(f"  {label}{root}")
    print()


@app.command(rich_help_panel=CONFIGURE, epilog="See also: mission add, scan",
             help="Show or update configuration")
def config(
    ctx: typer.Context,
    setup: Annotated[bool, typer.Option(
        "--setup", help="Re-run interactive setup")] = False,
    config_args: Annotated[Optional[list[str]], typer.Argument(
        help="'set <key> <value>', 'get <key>' (key: db_path), "
             "'add-root <dir>' or 'remove-root <dir>' (the kernel roots)")] = None,
) -> None:
    if setup:
        _setup_interactive()
        return
    cfg = state(ctx).config
    if not config_args:
        _show_config(cfg)
        return
    verb, *rest = config_args
    if verb == "get" and len(rest) == 1:
        key = rest[0]
        _require_config_key(cfg, key)
        print(getattr(cfg, key))
    elif verb == "set" and len(rest) == 2:
        from spice_kernel_db.config import save_config
        key, value = rest
        _require_config_key(cfg, key)
        setattr(cfg, key, value)
        save_config(cfg)
        print(f"{key} = {value}")
    elif verb == "add-root" and len(rest) == 1:
        _show_config(add_root(rest[0], cfg))
        print(f"  {prog()} scan {rest[0]} indexes it.")
    elif verb == "remove-root" and len(rest) == 1:
        try:
            _show_config(remove_root(rest[0], cfg))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Usage: {prog()} config [set <key> <value> | get <key> | "
              "add-root <dir> | remove-root <dir>]", file=sys.stderr)
        sys.exit(1)


_CONFIG_KEYS = ("db_path",)


def _require_config_key(cfg, key: str) -> None:
    if key not in _CONFIG_KEYS:
        print(f"Unknown key: {key}. Valid keys: {', '.join(_CONFIG_KEYS)}. "
              f"The kernel roots are edited with add-root and remove-root.", file=sys.stderr)
        sys.exit(1)


@app.command(rich_help_panel=MAINTAIN, epilog="See also: doctor, clean",
             help="Delete the database and start fresh")
def reset(
    ctx: typer.Context,
    yes: Annotated[bool, typer.Option(
        "-y", "--yes", help="Skip confirmation prompt")] = False,
) -> None:
    st = state(ctx)
    db_path = Path(st.db).expanduser()
    if not db_path.is_file():
        print(f"No database found at {db_path}")
        return
    if not yes and not _confirm(f"Delete database at {db_path}? [y/N]: "):
        print("Aborted.")
        return
    db_path.unlink()
    print(f"Database deleted: {db_path}")
    print("Kernel files are untouched, in:")
    for kernel_root in st.config.kernel_dirs:
        print(f"  {kernel_root}")
    print(f"\nTo re-index them:\n  {prog()} scan")


# --- mission add: the wizard and its non-interactive twin -----------------

class AmbiguousServer(Exception):
    """More than one known SPICE server carries the requested mission."""

    def __init__(self, mission: str, urls: list[str]):
        self.mission = mission
        self.urls = urls
        super().__init__(f"{mission} is on {len(urls)} servers")


def _choose_server() -> tuple[str, str]:
    """Prompt for a SPICE archive server. Returns ``(label, server_url)``."""
    server_names = list(SPICE_SERVERS.keys())
    print("\nAvailable SPICE archive servers:\n")
    for i, name in enumerate(server_names, 1):
        print(f"  [{i}] {name}  ({SPICE_SERVERS[name]})")
    print()
    while True:
        choice = _ask(f"Select server [1-{len(server_names)}]: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(server_names):
            server_label = server_names[int(choice) - 1]
            return server_label, SPICE_SERVERS[server_label]
        print("Invalid choice.")


def _match_ci(choice: str, names: list[str]) -> str | None:
    """Return the first case-insensitive match for *choice* in *names*, or None."""
    return next((n for n in names if n.lower() == choice.lower()), None)


def _select_mk_url_for_unsupported(server_url: str, mission_name: str) -> str | None:
    """Consult the curated registry for a mission lacking the default mk/.

    ``check_mk_availability`` already proved the default ``kernels/mk/`` path
    fails for this mission, so we probe only registry-supplied candidates.
    Prompts the user to pick when multiple hits are found.
    """
    reg_candidates = registry.registry_candidates(mission_name, server_url)
    if not reg_candidates:
        return None
    print(f"\nProbing registered alternate metakernel locations for {mission_name}...")
    hits = discover_mk_url(
        server_url, mission_name,
        registry_candidates=reg_candidates, include_default=False,
    )
    if not hits:
        return None
    if len(hits) == 1:
        print(f"Found: {hits[0]}")
        return hits[0]
    print(f"\nFound {len(hits)} alternate metakernel locations:\n")
    for i, url in enumerate(hits, 1):
        print(f"  [{i}] {url}")
    while True:
        choice = _ask(f"Select [1-{len(hits)}]: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(hits):
            return hits[int(choice) - 1]
        print("Invalid choice.")


def _choose_mission(server_url: str, server_label: str) -> tuple[str, str] | None:
    """Prompt for a mission. Returns ``(mission_name, mk_dir_url)`` or None on abort."""
    print(f"\nFetching missions from {server_label}...")
    all_missions = list_remote_missions(server_url)
    if not all_missions:
        print("No missions found.", file=sys.stderr)
        return None

    mk_status = check_mk_availability(server_url, all_missions, console=console)
    supported = [m for m in all_missions if mk_status.get(m)]
    unsupported = [m for m in all_missions if not mk_status.get(m)]

    if not supported and not unsupported:
        print("No missions with metakernel directories found.", file=sys.stderr)
        return None

    if supported:
        print(f"\nAvailable missions ({len(supported)} with metakernels):\n")
        for i, name in enumerate(supported, 1):
            print(f"  [{i:>3}] {name}")

    if unsupported:
        print(
            f"\nNo default mk/ directory ({len(unsupported)} missions — type "
            f"the name to consult the curated registry):"
        )
        print(f"  {', '.join(unsupported)}")

    print()
    while True:
        choice = _ask(
            f"Select mission [1-{len(supported)}] or type name: "
        ).strip()
        if choice.isdigit() and 1 <= int(choice) <= len(supported):
            name = supported[int(choice) - 1]
            return name, f"{server_url}{name}/kernels/mk/"
        if (name := _match_ci(choice, supported)):
            return name, f"{server_url}{name}/kernels/mk/"
        if (name := _match_ci(choice, unsupported)):
            url = _select_mk_url_for_unsupported(server_url, name)
            if url is None:
                print(
                    f"\nNo metakernel directory found for {name}. "
                    f"See docs/troubleshooting.qmd for how to contribute "
                    f"alternate locations to mission_registry.toml.",
                    file=sys.stderr,
                )
                return None
            return name, url
        print("Invalid choice.")


def _choose_dedup(mission_name: str) -> bool:
    """Prompt for deduplication preference. Returns True when enabled."""
    # Default-yes prompt, so EOF must mean yes here, not the _confirm default.
    try:
        answer = input(
            f"\nEnable deduplication for {mission_name}? [Y/n]: "
        ).strip().lower()
    except EOFError:
        print("\nstdin closed; keeping the default (enabled).", file=sys.stderr)
        return True
    return answer not in ("n", "no")


def _save_mission(
    db: KernelDB, mission_name: str, server_label: str, server_url: str,
    mk_dir_url: str, dedup: bool, *, next_steps: bool = True,
) -> None:
    """Persist the mission row and print a confirmation block."""
    db.add_mission(mission_name, server_url, mk_dir_url, dedup)
    dedup_str = "enabled" if dedup else "disabled"
    print(f"\nMission '{mission_name}' ({server_label}) configured.")
    print(f"  Deduplication: {dedup_str}")
    print(f"  mk/ directory: {mk_dir_url}")
    if not next_steps:
        return
    print("\nNext steps:")
    print(f"  {prog()} browse {mission_name}")
    print(f"  {prog()} get <metakernel>.tm --mission {mission_name}")


def _mission_add_interactive(
    db: KernelDB, no_dedup: bool, *, next_steps: bool = True,
) -> str | None:
    """Interactive mission setup: choose server → pick mission → configure.

    Returns the saved mission name, or None when the user aborted.
    """
    _require_interactive("mission add")
    server_label, server_url = _choose_server()
    chosen = _choose_mission(server_url, server_label)
    if chosen is None:
        return None
    mission_name, mk_dir_url = chosen
    dedup = False if no_dedup else _choose_dedup(mission_name)
    _save_mission(db, mission_name, server_label, server_url, mk_dir_url, dedup,
                  next_steps=next_steps)
    return mission_name


def _servers_hosting(name: str) -> dict[str, str]:
    """Every known server that lists *name*, in SPICE_SERVERS order.

    Maps each server URL to the mission name as that server spells it.
    """
    from concurrent.futures import ThreadPoolExecutor

    urls = list(SPICE_SERVERS.values())

    def _listed_as(url: str) -> str | None:
        try:
            return _match_ci(name, list_remote_missions(url))
        except (OSError, http.client.HTTPException):  # server down, or not a listing
            return None

    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        found = list(pool.map(_listed_as, urls))
    hosting = {url: listed for url, listed in zip(urls, found) if listed}
    if not hosting:
        # A mission archived only in a PDS bundle (VCO) is listed by no
        # server; the registry names the server that holds the bundle (#62).
        known = registry.registry_only_mission(name)
        if known and known[1] in SPICE_SERVERS:
            hosting = {SPICE_SERVERS[known[1]]: known[0]}
    return hosting


def _find_mk_dirs(name: str, server_url: str) -> list[str]:
    """Metakernel directories for *name* on *server_url*: default mk/, then the registry."""
    reg_candidates = registry.registry_candidates(name, server_url)
    return discover_mk_url(server_url, name, registry_candidates=reg_candidates)


def add_mission_by_name(db: KernelDB, name: str) -> str | None:
    """Look *name* up on the known servers and configure it, for ``browse <name>``.

    When more than one server lists the mission, PREFERRED_SERVER is used and
    the output says how to choose another. Returns the saved mission name, or
    None (with the reason on stderr) when it cannot be configured.
    """
    print(f"'{name}' is not configured yet; looking it up on the known servers...")
    hosting = _servers_hosting(name)
    if not hosting:
        checked = ", ".join(f"{label} ({url})" for label, url in SPICE_SERVERS.items())
        print(f"No known server lists a mission called '{name}'.\n"
              f"  Servers checked: {checked}\n"
              f"  Run '{prog()} mission add' to pick from their lists.",
              file=sys.stderr)
        return None
    preferred = SPICE_SERVERS[PREFERRED_SERVER]
    server_url = preferred if preferred in hosting else next(iter(hosting))
    mission_name = hosting[server_url]
    server_label = server_label_for(server_url)

    hits = _find_mk_dirs(mission_name, server_url)
    if len(hits) != 1:
        found = "no metakernel directory" if not hits else "several metakernel directories"
        print(f"{mission_name} on {server_label}: {found} found.\n"
              f"  Run '{prog()} mission add {mission_name} "
              f"--server-url {server_url} --mk-dir-url <url>' to set it by hand.",
              file=sys.stderr)
        return None

    _save_mission(db, mission_name, server_label, server_url, hits[0], True,
                  next_steps=False)
    for other in (u for u in hosting if u != server_url):
        print(f"  Also listed on {server_label_for(other)}. To use that copy instead:\n"
              f"    {prog()} mission remove {mission_name}\n"
              f"    {prog()} mission add {mission_name} --server-url {other}")
    print()
    return mission_name


def _infer_server_url(name: str, server_url_arg: str | None) -> str | None:
    """Infer the server URL from --server-url, or a UNIQUE match in SPICE_SERVERS.

    Returns None when nothing can be inferred. Raises AmbiguousServer when more
    than one known server carries the mission.

    Issue #13: this used to return the first server that had the mission, so
    `skd mission add JUICE` silently configured NASA's NAIF mirror even though
    JUICE is published on ESA first and the mirror can lag. The help text had
    always promised that a positional name needs --server-url "unless the name
    is unambiguous on a known server"; now the code enforces that.
    """
    if server_url_arg:
        return server_url_arg if server_url_arg.endswith("/") else server_url_arg + "/"

    hits = list(_servers_hosting(name))
    if len(hits) > 1:
        raise AmbiguousServer(name, hits)
    return hits[0] if hits else None


def _mission_add_noninteractive(
    db: KernelDB, name: str | None, server_url_arg: str | None,
    mk_dir_url: str | None, no_dedup: bool,
) -> None:
    """Non-interactive mission add. Either --mk-dir-url, or discover from --server-url."""
    if not name:
        print(
            "mission add: --mk-dir-url requires a positional mission name.",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        server_url = _infer_server_url(name, server_url_arg)
    except AmbiguousServer as exc:
        listed = "\n".join(
            f"    --server {server_label_for(u)}   ({u})" for u in exc.urls
        )
        print(
            f"mission add: '{name}' is published on "
            f"{len(exc.urls)} known servers:\n{listed}\n"
            f"  Re-run with one of them. ESA missions are often published on "
            f"ESA first, so the NAIF mirror can lag.",
            file=sys.stderr,
        )
        sys.exit(2)
    if server_url is None:
        print(
            f"mission add: cannot determine server URL for '{name}'. "
            f"Pass --server-url explicitly.",
            file=sys.stderr,
        )
        sys.exit(2)
    server_label = server_label_for(server_url)

    if mk_dir_url:
        if not mk_dir_url.endswith("/"):
            mk_dir_url += "/"
        if not probe_mk_candidates([mk_dir_url]):
            print(
                f"mission add: --mk-dir-url did not respond to HEAD: {mk_dir_url}",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        hits = _find_mk_dirs(name, server_url)
        if not hits:
            print(
                f"mission add: no metakernel directory found for "
                f"'{name}' on {server_url}. Re-run with --mk-dir-url, "
                f"or see docs/troubleshooting.qmd.",
                file=sys.stderr,
            )
            sys.exit(1)
        if len(hits) > 1:
            print(
                f"mission add: multiple metakernel directories responded for "
                f"'{name}'. Re-run with --mk-dir-url <one of>:",
                file=sys.stderr,
            )
            for url in hits:
                print(f"  {url}", file=sys.stderr)
            sys.exit(1)
        mk_dir_url = hits[0]

    _save_mission(db, name, server_label, server_url, mk_dir_url, not no_dedup)
