"""Acquire panel: browse, get, update (all tracked metakernels)."""

from __future__ import annotations

import sys
import urllib.error
from enum import Enum
from typing import Annotated, Optional

import typer
from rich.panel import Panel

from spice_kernel_db.progname import prog
from spice_kernel_db.db import AmbiguousKernelRoot, KernelDB, MetakernelUnreachableError
from spice_kernel_db.hashing import guess_mission
from spice_kernel_db.remote import (
    SPICE_SERVERS, Probe, ProbeResult, archive_url, is_archive_url, probe_url,
)

from ._app import ACQUIRE, HiddenArgsCommand, app, open_db, rename_note, state
from .configure import _mission_add_interactive, add_mission_by_name
from .prompts import (
    INVALID,
    _confirm,
    _interactive,
    _interactive_select_metakernel,
    _mission_table,
    _pick_index,
    _pick_root,
    _resolve_mission_mk_dir,
    _menu,
    console,
)

MissionOverride = Annotated[Optional[str], typer.Option(
    "--mission", help="Override auto-detected mission name")]
DownloadDir = Annotated[Optional[str], typer.Option(
    "--download-dir", help="Kernel root to download into (default: the root that "
                           "already holds the metakernel or its mission)")]
Yes = Annotated[bool, typer.Option("-y", "--yes", help="Skip confirmation prompt")]
Force = Annotated[bool, typer.Option(
    "--force", help="Re-download all kernels even if already on disk")]


class SortBy(str, Enum):
    name = "name"
    date = "date"


@app.command(rich_help_panel=ACQUIRE, epilog="See also: get, mission add",
             help="Browse remote metakernels in a mission's mk/ directory on NAIF or ESA")
def browse(
    ctx: typer.Context,
    url: Annotated[Optional[str], typer.Argument(
        help="URL to a mission's mk/ directory, or a mission name "
             "(omit to pick from the configured missions; an unconfigured "
             "name is looked up on NAIF and ESA and added)")] = None,
    mission: MissionOverride = None,
    show_versioned: Annotated[bool, typer.Option(
        "--show-versioned", help="Show versioned snapshots under each metakernel")] = False,
    sort_by: Annotated[SortBy, typer.Option(
        "--sort",
        help="Row ordering: 'name' (default, alphabetical) or 'date' "
             "(by latest remote date ascending — newest at the bottom)")] = SortBy.name,
    archived: Annotated[bool, typer.Option(
        "--archived",
        help="Browse the mission's former_versions/ subdirectory instead "
             "of the live mk/ listing — for older versioned metakernels "
             "that have been superseded")] = False,
    filter_: Annotated[Optional[str], typer.Option(
        "--filter", metavar="SUBSTRING",
        help="Case-insensitive substring filter on metakernel filenames "
             "(useful for narrowing large archive listings, e.g. "
             "--filter crema_5_1)")] = None,
) -> None:
    def _maybe_archive(u: str) -> str:
        return u.rstrip("/") + "/former_versions/" if archived else u

    def _show(db: KernelDB, mk_dir_url: str, mission_name: str | None) -> None:
        db.browse_remote_metakernels(
            mk_dir_url,
            mission=mission_name,
            show_versioned=show_versioned,
            sort_by=sort_by.value,
            filter=filter_,
            archived=archived,
        )

    with open_db(ctx) as db:
        if url:
            # If not a URL, treat as a mission name
            if not url.startswith("http"):
                m = db.get_mission(url)
                if not m:
                    added = add_mission_by_name(db, url)
                    if added is None:
                        return
                    m = db.get_mission(added)
                url = m["mk_dir_url"]
                mission = mission or m["name"]
            url = _maybe_archive(url)
            try:
                _show(db, url, mission)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                print(
                    f"No metakernel directory found at:\n  {url}\n\n"
                    f"This mission may not publish metakernels at this location.\n"
                    f"Use '{prog()} mission remove' and re-add with the correct URL.",
                    file=sys.stderr,
                )
            except urllib.error.URLError as e:
                print(f"Could not connect to server:\n  {url}\n  {e.reason}", file=sys.stderr)
            return

        # No args — pick a mission to browse interactively
        missions = db.list_missions()
        if not missions:
            if not _interactive():
                servers = "\n".join(f"  {label}: {u}" for label, u in SPICE_SERVERS.items())
                print("No configured missions. Name one to look it up on the "
                      f"known servers, e.g. '{prog()} browse JUICE', or run "
                      f"'{prog()} mission add' to pick from their lists:\n{servers}")
                return
            print("No configured missions yet. Pick one from a server:")
            added = _mission_add_interactive(db, no_dedup=False, next_steps=False)
            if added is None:
                return
            missions = [db.get_mission(added)]
        if len(missions) == 1:
            m = missions[0]
            console.print(f"Browsing [bold]{m['name']}[/bold]...\n")
            _show(db, _maybe_archive(m["mk_dir_url"]), m["name"])
            return

        _menu().print(_mission_table(missions, "Select a mission to browse"))
        # quiet_eof: this menu has always returned silently on EOF.
        idx = _pick_index(f"\nSelect mission [1-{len(missions)}]: ", len(missions),
                          invalid=INVALID, quiet_eof=True)
        if idx is None:
            return
        m = missions[idx]
        console.print(f"\nBrowsing [bold]{m['name']}[/bold]...\n")
        _show(db, _maybe_archive(m["mk_dir_url"]), m["name"])


def _locate_remote_metakernel(mk_dir_url: str, filename: str, yes: bool = False) -> str:
    """URL of *filename* under mk/ or former_versions/; exits when neither answers.

    A file found only in former_versions/ is used on a yes or with -y (#61).
    """
    live_url = mk_dir_url + filename
    archive_url = mk_dir_url + "former_versions/" + filename
    live = probe_url(live_url)
    archive = Probe(ProbeResult.ABSENT) if live.ok else probe_url(archive_url)
    if live.ok:
        return live_url
    if archive.ok:
        if yes:
            console.print(f"[dim]Not in mk/, using archived copy: former_versions/{filename}[/dim]")
            return archive_url
        if not _interactive():
            print(f"{filename} is archived on the server:\n  {archive_url}\n"
                  f"Pass -y to get it from there.", file=sys.stderr)
            sys.exit(2)
        if _confirm(f"{filename} is archived on the server (former_versions/). "
                    f"Get it anyway? [y/N]: "):
            return archive_url
        print(f"Not fetched: {filename}.")
        sys.exit(0)
    if live.unreachable or archive.unreachable:
        # The server never gave us a status, so we do not know whether the
        # file is there. Saying "not found" here was issue #10: a slow ESA
        # handshake read as a missing file.
        unreachable = live if live.unreachable else archive
        print(
            f"Could not reach the server for '{filename}' "
            f"({unreachable.detail}).\n"
            f"  Tried:\n"
            f"    {live_url}  [{live.detail or 'ok'}]\n"
            f"    {archive_url}  [{archive.detail or 'ok'}]\n"
            f"  The metakernel may still exist. Retry, or raise the "
            f"timeout if this server is habitually slow.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(
        f"Metakernel '{filename}' not found.\n"
        f"  Tried:\n"
        f"    {live_url}  [{live.detail}]\n"
        f"    {archive_url}  [{archive.detail}]",
        file=sys.stderr,
    )
    sys.exit(1)


@app.command(rich_help_panel=ACQUIRE, epilog="See also: browse, update, import",
             help="Download a metakernel and the kernels it needs that are missing")
def get(
    ctx: typer.Context,
    url: Annotated[Optional[str], typer.Argument(
        help="Full URL, a tracked metakernel (re-fetched from its source), or a "
             ".tm filename on the configured mission's server. "
             "Omit to pick from the server listing at a terminal.")] = None,
    download_dir: DownloadDir = None,
    mission: MissionOverride = None,
    yes: Yes = False,
    force: Force = False,
) -> None:
    st = state(ctx)
    with open_db(ctx) as db:
        alias_filename: str | None = None
        if url is None:
            # Interactive selection — fetch remote listing
            selection = _interactive_select_metakernel(db, mission)
            if not selection:
                return
            url, alias_filename = selection
            mission = mission or guess_mission(url)
        elif not url.startswith("http"):
            if db.registry_row(url, mission=mission) is not None:
                # Tracked already: re-fetch from the stored source, download
                # what is missing, re-index (what `update <name>` did, #47).
                _refetch(db, url, mission=mission, download_dir=download_dir,
                         yes=yes, force=force, verbose=st.verbose)
                return
            # A filename on the mission's server
            mk_dir_url, mission_name = _resolve_mission_mk_dir(db, mission)
            if not mk_dir_url:
                return
            url = _locate_remote_metakernel(mk_dir_url, url, yes=yes)
            mission = mission or mission_name
        kwargs = {"mission": mission, "yes": yes, "force": force,
                  "alias_filename": alias_filename, "verbose": st.verbose}
        try:
            db.get_metakernel(url, download_dir=download_dir, **kwargs)
        except AmbiguousKernelRoot as e:
            # Several roots and none holds this mission yet: ask (exit 2 in
            # a script), then fetch again into the chosen root.
            chosen = _pick_root(e, hint=f"{prog()} get {url} --download-dir <root>")
            db.get_metakernel(url, download_dir=chosen, **kwargs)


def _refetch(db: KernelDB, name: str, **kwargs) -> None:
    """``update_metakernel`` with the archived, no-source and unreachable-source messages."""
    if not kwargs.get("yes") and not _interactive():
        archived = False  # nobody to ask; the archived case gets its -y hint below
    else:
        archived = None
    try:
        result = db.update_metakernel(name, archived=archived, **kwargs)
    except AmbiguousKernelRoot:
        raise  # main() maps it to exit 2; it is a LookupError too
    except MetakernelUnreachableError as e:
        # Checked before LookupError, its base class: until #61 the panel never showed.
        archive_at = archive_url(e.url)
        if not is_archive_url(e.url) and probe_url(archive_at).ok:
            print(f"{e.filename} is archived on the server:\n  {archive_at}\n"
                  f"Pass -y to get it from there.", file=sys.stderr)
            sys.exit(2)
        console.print(Panel(
            f"[red]The remote metakernel is no longer available.[/red]\n\n"
            f"  URL:      {e.url}\n"
            f"  Status:   HTTP {e.status}\n"
            f"  Filename: {e.filename}\n\n"
            f"It is not in the server's [italic]former_versions/[/italic] either.\n\n"
            f"To drop every registry row whose source is gone, run:\n"
            f"  [bold]{prog()} clean --registry[/bold]\n"
            f"or remove just this one:\n"
            f"  [bold]{prog()} rm {e.filename}[/bold]",
            title="Metakernel unreachable",
            border_style="red",
        ))
        sys.exit(2)
    except LookupError as e:
        # Tracked by scan or import: no source URL and no mission mk/ URL.
        print(f"{e}", file=sys.stderr)
        sys.exit(1)
    if result.get("archived"):
        print(f"Not fetched: {name} stays as it is.")


RefreshOpt = Annotated[bool, typer.Option(
    "--refresh",
    help="Ask the server for every kernel size again (default: reuse the sizes it "
         "gave earlier today)")]


@app.command(rich_help_panel=ACQUIRE, epilog="See also: update, check-full",
             help="Report what changed on the servers for every tracked metakernel: "
                  "missing kernels, newer snapshots, archived versions. Writes nothing")
def outdated(ctx: typer.Context, refresh: RefreshOpt = False) -> list[dict]:
    with open_db(ctx, read_only=True) as db:
        report = db.update_all(dry_run=True, verbose=state(ctx).verbose, refresh=refresh)
    if ctx.info_name == "outdated" and _rows_with_work(report):
        console.print("[dim]Nothing written: skd update performs these updates.[/dim]")
    return report


def _rows_with_work(report: list[dict]) -> set[str]:
    """The metakernels an update would download for, move or re-point."""
    return {row["filename"] for row in report
            if (row["count"] or row["note"]) and not row["error"]}


@app.command(rich_help_panel=ACQUIRE, epilog="See also: outdated, get, check-full",
             cls=HiddenArgsCommand,
             help="Perform the available updates of every tracked metakernel, after "
                  "showing them (what outdated reports) and asking once")
def update(
    ctx: typer.Context,
    metakernel: Annotated[Optional[str], typer.Argument(hidden=True)] = None,
    yes: Annotated[bool, typer.Option(
        "-y", "--yes", help="Do not ask; needed when stdin is not a terminal")] = False,
    refresh: RefreshOpt = False,
    execute: Annotated[bool, typer.Option("--execute", hidden=True)] = False,
    # The two below serve only the pre-#47 form `update <name>`.
    mission: Annotated[Optional[str], typer.Option("--mission", hidden=True)] = None,
    force: Annotated[bool, typer.Option("--force", hidden=True)] = False,
) -> None:
    if metakernel is not None:
        rename_note(f"update {metakernel}", f"get {metakernel}")
        get(ctx, url=metakernel, mission=mission, yes=yes, force=force)
        return
    if execute:
        print("note: 'update --execute' is now 'update'; 'outdated' only reports",
              file=sys.stderr)
        yes = True
    # No --download-dir here: each metakernel re-fetches into its own root
    # (root_for), and one directory for every root's metakernels would undo that.
    plan = outdated(ctx, refresh=refresh)
    todo = _rows_with_work(plan)
    if not todo:
        return
    if not yes:
        if not _interactive():
            console.print("[dim]Nothing done: stdin is not a terminal; "
                          "pass --yes to perform these updates.[/dim]")
            return
        if not typer.confirm("Perform these updates?", default=False):
            console.print("[dim]Nothing done.[/dim]")
            return
    # Only the metakernels with work are fetched again; the plan's sizes are today's cache.
    with open_db(ctx) as db:
        db.update_all(dry_run=False, verbose=state(ctx).verbose, only=todo)
