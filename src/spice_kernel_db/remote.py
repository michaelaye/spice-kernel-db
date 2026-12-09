"""Remote SPICE kernel operations — fetch, resolve, and download."""

from __future__ import annotations

import enum
import http.client
import re
import socket
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urljoin

from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from spice_kernel_db.hashing import VERSION_TAG_RE as _VERSION_TAG_RE  # the tests import it from here
from spice_kernel_db.hashing import strip_version_tag
from spice_kernel_db.parser import ParsedMetakernel

if TYPE_CHECKING:
    import requests

# Network timeouts, measured against spiftp.esac.esa.int on
# 2026-09-18 with 30 fresh connections at 8-way concurrency:
#
#   TCP+TLS handshake      median 3.30 s   p90 5.44 s   max 12.58 s
#   response after that    median 0.05 s   p90 1.06 s   max  4.05 s
#
# Two of those 30 connections never completed the handshake at all, hanging
# for 19 s and 70 s. With no timeout (the pre-0.20.0 behaviour) a single such
# connection stalls its worker for as long as the server keeps the socket
# open, which is the main reason a 102-kernel metakernel could take minutes.
#
# The connect timeout has to clear the *handshake* tail, not just the 0.05 s
# TCP connect: urllib3 leaves the connect timeout on the socket while it
# wraps it in TLS, so a slow ESA handshake is charged against this budget.
#
# As of this change these bound EVERY request in this module, not only the
# size queries: before, list_remote_metakernels, list_remote_missions,
# _fetch_metakernel and download_kernel called urlopen() with no timeout at
# all, so one stalled ESA socket hung browse/get/update indefinitely (#12).
#
# PROBE_TIMEOUT covers a single user-requested HEAD. It used to be 5.0 s,
# below the p90 handshake above, so roughly one probe in ten failed on a
# healthy server and get reported the metakernel as missing (#10).
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 10.0

PROBE_TIMEOUT = CONNECT_TIMEOUT

# Known SPICE archive servers
SPICE_SERVERS: dict[str, str] = {
    "NASA": "https://naif.jpl.nasa.gov/pub/naif/",
    "ESA": "https://spiftp.esac.esa.int/data/SPICE/",
}

# Server used when a mission is listed on more than one known server. NAIF
# mirrors ESA missions, and the mirror can lag behind ESA (#13).
PREFERRED_SERVER = "ESA"

# Regex for Apache mod_autoindex directory entries (trailing /)
# Handles both plain-text (NASA) and table-based (ESA) formats.
_DIR_ENTRY_RE = re.compile(
    r'<a href="([^"]+/)">[^<]+</a>'
    r".+?"
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2})"
)


# Regex for Apache mod_autoindex .tm file entries.
# Handles both plain-text (NASA) and table-based (ESA) formats.
# Case-insensitive on the .tm extension (ESA uses .TM for some missions).
_DIR_LISTING_RE = re.compile(
    r'<a href="([^"]+\.[tT][mM])">[^<]+</a>'
    r".+?"
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2})"
    r".+?"
    r"(\d[\d.]*[KMGT]?)"
)


@dataclass
class RemoteMetakernel:
    """A metakernel entry parsed from a remote Apache directory listing."""

    filename: str
    url: str
    date: str  # "2025-11-27 09:30"
    size: str  # "12K"
    base_name: str  # filename with version tag stripped
    version_tag: str | None  # "v461_20251127_001" or None


GENERIC_KERNELS_URL = SPICE_SERVERS["NASA"] + "generic_kernels/"
"""NAIF's generic kernels: one file per name, never reissued with different data."""

_GENERIC_TOP_DIRS = ("lsk/", "pck/", "spk/planets/", "spk/satellites/", "spk/stations/")
GENERIC_KERNEL_DIRS = _GENERIC_TOP_DIRS + tuple(d + "a_old_versions/" for d in _GENERIC_TOP_DIRS)
"""Folders of :data:`GENERIC_KERNELS_URL` whose file names count as generic kernels.

NAIF keeps superseded versions (``naif0008.tls``, ``de403s.bsp``) in ``a_old_versions/``.
"""

_FILE_ENTRY_RE = re.compile(r'<a href="([^"/?]+)">')


def generic_kernel_folders() -> dict[str, str]:
    """Map each file name in NAIF's generic kernel folders, lower-cased, to its folder.

    The folder is the one below :data:`GENERIC_KERNELS_URL` that lists the file, so
    ``naif0012.tls`` maps to ``"lsk"``, ``naif0008.tls`` to ``"lsk/a_old_versions"`` and
    ``de403s.bsp`` to ``"spk/planets/a_old_versions"``; :func:`generic_kernel_url` joins the two.

    A mission's archive often carries a copy of such a file with a label added to its
    comments, so the bytes differ while the data SPICE loads is the same (#32). skd reuses a
    local copy of that name when its size equals NAIF's original. A folder that cannot be read
    is skipped, so a network failure means fewer reused names, never wrong ones.
    """
    folders: dict[str, str] = {}
    for folder in GENERIC_KERNEL_DIRS:
        try:
            with urllib.request.urlopen(
                GENERIC_KERNELS_URL + folder, timeout=CONNECT_TIMEOUT,
            ) as resp:
                html = resp.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        for m in _FILE_ENTRY_RE.finditer(html):
            folders.setdefault(m.group(1).lower(), folder.rstrip("/"))
    return folders


def generic_kernel_url(name: str, folder: str) -> str:
    """URL of NAIF's original of the generic kernel *name* listed in *folder*."""
    return f"{GENERIC_KERNELS_URL}{folder}/{name.lower()}"


ARCHIVE_DIR = "former_versions"
"""Where NAIF and ESA move a versioned metakernel once a newer one is out (#58)."""


def archive_url(url: str) -> str:
    """The ``mk/former_versions/`` URL of the metakernel at *url* in ``mk/``."""
    mk_dir, filename = url.rsplit("/", 1)
    return f"{mk_dir}/{ARCHIVE_DIR}/{filename}"


def is_archive_url(url: str) -> bool:
    """Whether *url* names a file in a ``former_versions/`` directory."""
    return url.rsplit("/", 2)[-2] == ARCHIVE_DIR if url.count("/") >= 2 else False


def _progress(*columns, console: Console | None, transient: bool = False) -> Progress:
    """A progress bar on *console*; without one it is disabled, so a library call draws nothing (#49)."""
    return Progress(*columns, console=console, disable=console is None, transient=transient)


def list_remote_metakernels(mk_dir_url: str) -> list[RemoteMetakernel]:
    """Parse an Apache directory listing to extract .tm metakernels.

    Fetches the HTML from *mk_dir_url*, extracts ``.tm`` file entries,
    strips version tags to compute ``base_name``, and returns the list
    sorted by (base_name, filename).

    Entries under ``former_versions/`` are excluded.
    """
    if not mk_dir_url.endswith("/"):
        mk_dir_url += "/"

    with urllib.request.urlopen(mk_dir_url, timeout=CONNECT_TIMEOUT) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    results: list[RemoteMetakernel] = []
    for m in _DIR_LISTING_RE.finditer(html):
        filename, date, size = m.group(1), m.group(2), m.group(3)

        # Skip entries from subdirectories (e.g. former_versions/)
        if "/" in filename:
            continue

        # Extract version tag if present
        tag_match = _VERSION_TAG_RE.search(filename)
        version_tag = tag_match.group(1).lstrip("_") if tag_match else None  # "v461_20251127_001"
        base_name = strip_version_tag(filename)

        results.append(RemoteMetakernel(
            filename=filename,
            url=urljoin(mk_dir_url, filename),
            date=date,
            size=size,
            base_name=base_name,
            version_tag=version_tag,
        ))

    results.sort(key=lambda r: (r.base_name, r.filename))
    return results


def list_remote_missions(server_url: str) -> list[str]:
    """List available mission directories from a SPICE archive server.

    Parses the Apache directory listing at *server_url* and returns
    mission directory names (e.g. ``['CASSINI', 'JUICE', 'MRO']``).

    Directories that don't look like missions (e.g. ``toolkit/``,
    ``cosmographia/``, ``misc/``) are included — the caller can
    filter if needed.
    """
    if not server_url.endswith("/"):
        server_url += "/"

    with urllib.request.urlopen(server_url, timeout=CONNECT_TIMEOUT) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    missions: list[str] = []
    for m in _DIR_ENTRY_RE.finditer(html):
        dirname = m.group(1).rstrip("/")
        # Skip parent directory link and hidden dirs
        if dirname in (".", "..") or dirname.startswith("."):
            continue
        missions.append(dirname)

    missions.sort()
    return missions


def known_missions(
    servers: dict[str, str] | None = None, *, console: Console | None = None,
) -> list[dict]:
    """Every mission on the known SPICE servers, with where its metakernels come from.

    For each server the top-level listing is read, and each mission directory gets a HEAD request
    for ``kernels/mk/`` (in parallel). A mission without that directory still has metakernels when
    the curated registry (``mission_registry.toml``) points it at a PDS archive bundle on that
    server; missions that only the registry knows (Akatsuki, Hayabusa2) are added. The registry
    entries are not probed here: they were verified when they were added.

    Parameters
    ----------
    servers : dict[str, str] | None, default None
        Server label to base URL; the known servers (``SPICE_SERVERS``) when omitted.
    console : rich.console.Console | None, default None
        Where the probe's progress bar draws; none without one.

    Returns
    -------
    list[dict]
        One dict per mission and server, sorted by mission: ``mission``, ``server`` (label),
        ``source`` (``"mk"`` for the server's ``kernels/mk/``, ``"registry"`` for a PDS archive
        bundle from the registry, ``None`` for no known metakernels) and ``error`` (``None``, or
        why a server could not be listed; that server's row then has ``mission`` ``None``).
    """
    from spice_kernel_db.registry import load_registry, registry_candidates

    rows: list[dict] = []
    for label, url in (servers or SPICE_SERVERS).items():
        base = url if url.endswith("/") else url + "/"
        try:
            names = list_remote_missions(base)
        except OSError as exc:
            rows.append({"mission": None, "server": label, "source": None,
                         "error": f"could not list {base}: {exc}"})
            continue
        has_mk = check_mk_availability(base, names, console=console)
        for name in names:
            if has_mk.get(name):
                source = "mk"
            elif any(c.startswith(base) for c in registry_candidates(name, base)):
                source = "registry"
            else:
                source = None
            rows.append({"mission": name, "server": label, "source": source, "error": None})
        listed = {n.lower() for n in names}
        for mission, entry in load_registry().items():
            if entry.server == label and mission.lower() not in listed:
                rows.append({"mission": mission, "server": label, "source": "registry",
                             "error": None})
    return sorted(rows, key=lambda r: ((r["mission"] or "").lower(), r["server"]))


# Fallback candidate template probed when no registry candidate matches.
# Placeholders: {server}, {m}.
#
# An empirical survey of NAIF (https://naif.jpl.nasa.gov/pub/naif/) found that
# every mission either has the standard ``kernels/mk/`` directory or no
# curated metakernel folder at all — none of the obvious alternatives
# (``spice_kernels/mk/``, ``data/spice/mk/``, ``data/mk/``,
# ``kernels/mk/former_versions/``) is in use. So the default list contains
# only the standard path. Real alternate locations (typically PDS bundles)
# should be added explicitly via the curated registry or ``--mk-dir-url``.
DEFAULT_ALT_MK_PATHS: tuple[str, ...] = (
    "{server}{m}/kernels/mk/",
)


class ProbeResult(enum.Enum):
    """Outcome of a single HEAD probe.

    Separate members for ABSENT and UNREACHABLE because the caller must not
    report them the same way: a 404 means the file is not there, a timeout
    means we do not know (#10). The old boolean collapsed both to False and
    `get` printed "not found" for a server that was merely slow.
    """

    PRESENT = "present"
    ABSENT = "absent"
    UNREACHABLE = "unreachable"


@dataclass
class Probe:
    """A probe outcome and, when it failed, why."""

    result: ProbeResult
    detail: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is ProbeResult.PRESENT

    @property
    def unreachable(self) -> bool:
        return self.result is ProbeResult.UNREACHABLE


def probe_url(url: str, timeout: float = PROBE_TIMEOUT) -> Probe:
    """HEAD *url* and classify the outcome.

    An HTTP status is an answer from the server, so 404 (and any other 4xx/5xx)
    means ABSENT. Anything that prevents us getting a status at all -- timeout,
    DNS failure, refused connection, reset -- is UNREACHABLE, because the file
    may well exist.
    """
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return Probe(ProbeResult.PRESENT)
    except urllib.error.HTTPError as exc:
        return Probe(ProbeResult.ABSENT, f"HTTP {exc.code}")
    except (TimeoutError, socket.timeout):
        return Probe(ProbeResult.UNREACHABLE, f"no response within {timeout:.0f} s")
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return Probe(
                ProbeResult.UNREACHABLE, f"no response within {timeout:.0f} s"
            )
        return Probe(ProbeResult.UNREACHABLE, str(reason))
    except (OSError, http.client.HTTPException) as exc:  # socket-level, or a malformed response
        return Probe(ProbeResult.UNREACHABLE, str(exc))


def _head_ok(url: str, timeout: float = PROBE_TIMEOUT) -> bool:
    """Return True if a HEAD request to *url* responds successfully.

    Kept for the bulk callers (availability sweeps), which only need a yes/no
    and treat an unreachable server as "not available". Single, user-requested
    probes should call probe_url() so they can tell the two apart.
    """
    return probe_url(url, timeout).ok


def check_mk_availability(
    server_url: str, missions: list[str], *, max_workers: int = 16,
    console: Console | None = None,
) -> dict[str, bool]:
    """Check which missions have a ``kernels/mk/`` directory.

    Sends parallel HEAD requests to ``{server_url}{mission}/kernels/mk/``
    and returns a mapping of mission name → availability. The progress bar
    draws on *console*; without one there is no bar (#49).
    """
    if not server_url.endswith("/"):
        server_url += "/"

    def _check(name: str) -> tuple[str, bool]:
        url = f"{server_url}{name}/kernels/mk/"
        return name, _head_ok(url)

    result: dict[str, bool] = {}
    with _progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console, transient=True,
    ) as progress:
        task_id = progress.add_task("Checking metakernel directories", total=len(missions))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_check, m): m for m in missions}
            for future in as_completed(futures):
                name, available = future.result()
                result[name] = available
                progress.advance(task_id)
    return result


def probe_mk_candidates(
    urls: list[str], *, max_workers: int = 8, timeout: float = 5.0
) -> list[str]:
    """Probe candidate metakernel directory URLs in parallel.

    Sends a HEAD request to each URL and returns those that respond
    successfully, **preserving the input order** (which encodes priority).
    Duplicates in the input are collapsed.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            ordered.append(u)

    if not ordered:
        return []
    if len(ordered) == 1:
        return ordered if _head_ok(ordered[0], timeout) else []

    status: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_head_ok, u, timeout): u for u in ordered}
        for future in as_completed(futures):
            status[futures[future]] = future.result()
    return [u for u in ordered if status.get(u)]


def discover_mk_url(
    server_url: str,
    mission: str,
    *,
    registry_candidates: list[str] | None = None,
    include_default: bool = True,
    timeout: float = 5.0,
) -> list[str]:
    """Discover live metakernel directory URLs for *mission*.

    Composes registry-supplied candidates (highest priority) with the
    default ``kernels/mk/`` probe (unless ``include_default=False``),
    expands placeholders, dedups, and returns those that respond 200.
    Order is preserved (priority).
    """
    if not server_url.endswith("/"):
        server_url += "/"

    candidates: list[str] = list(registry_candidates or [])
    if include_default:
        for tmpl in DEFAULT_ALT_MK_PATHS:
            candidates.append(tmpl.format(server=server_url, m=mission))

    return probe_mk_candidates(candidates, timeout=timeout)


def server_label_for(server_url: str) -> str:
    """Reverse-lookup the canonical label for a server URL ('NASA', 'ESA', or 'custom')."""
    for label, url in SPICE_SERVERS.items():
        if url == server_url:
            return label
    return "custom"


def fetch_metakernel(url: str) -> str:
    """Download metakernel text content from a URL."""
    return _fetch_metakernel(url)[0]


def _fetch_metakernel(url: str) -> tuple[str, str]:
    """Download metakernel; return (text, final_url_after_redirects)."""
    with urllib.request.urlopen(url, timeout=CONNECT_TIMEOUT) as resp:
        text = resp.read().decode("utf-8", errors="replace")
        return text, resp.geturl()


def resolve_kernel_urls(
    mk_url: str, parsed: ParsedMetakernel
) -> list[str]:
    """Resolve each KERNELS_TO_LOAD entry to a full URL.

    The metakernel's PATH_VALUES are interpreted relative to the
    metakernel's own directory URL, then substituted into each
    kernel entry.

    Example:
        mk_url  = "https://naif.jpl.nasa.gov/.../mk/juice.tm"
        PATH_VALUES  = ('..')
        PATH_SYMBOLS = ('KERNELS')
        entry = '$KERNELS/lsk/naif0012.tls'
        → "https://naif.jpl.nasa.gov/.../kernels/lsk/naif0012.tls"

    A metakernel in a PDS3 volume's ``extras/mk/`` (any case) resolves its
    PATH_VALUES against the volume root instead: ``'./data'`` in
    ``.../cosp_1000/extras/mk/cas_2017_v05.tm`` gives ``.../cosp_1000/data/``.
    """
    # Base directory of the metakernel URL
    if not mk_url.endswith("/"):
        mk_dir = mk_url.rsplit("/", 1)[0] + "/"
    else:
        mk_dir = mk_url

    # A PDS3 archive volume keeps its metakernels in extras/mk/ and writes
    # PATH_VALUES relative to the volume root ('./data'), where its readme
    # tells the user to start. Every other layout, PDS4 bundles included
    # ('..'), is relative to the metakernel's own directory.
    base_dir = mk_dir
    if mk_dir.lower().endswith("/extras/mk/"):
        base_dir = mk_dir[: -len("extras/mk/")]

    # Build symbol → resolved URL base mapping
    symbol_urls: dict[str, str] = {}
    for sym, val in zip(parsed.path_symbols, parsed.path_values):
        resolved = urljoin(base_dir, val)
        if not resolved.endswith("/"):
            resolved += "/"
        symbol_urls[sym] = resolved

    # H3: replace longest symbols first so e.g. $KERNELS_DATA doesn't
    # get clobbered by an earlier $KERNELS replacement.
    ordered = sorted(symbol_urls.items(), key=lambda kv: -len(kv[0]))

    urls: list[str] = []
    for raw in parsed.kernels:
        url = raw
        for sym, base_url in ordered:
            url = url.replace(f"${sym}/", base_url).replace(f"${sym}", base_url)
        urls.append(url)

    return urls


_thread_local = threading.local()


def _size_session() -> requests.Session:
    """Return this thread's keep-alive session for size queries.

    One session per worker thread, so the ~1-3 s TLS handshake to the archive
    is paid once per thread instead of once per kernel. A session per thread
    (rather than one shared session) also keeps us clear of the thread-safety
    caveats around sharing a ``requests.Session``.
    """
    # Imported here, not at module level: ``requests`` costs ~60 ms to
    # import and only size queries need it (#26).
    import requests
    from requests.adapters import HTTPAdapter, Retry

    session = getattr(_thread_local, "size_session", None)
    if session is None:
        adapter = HTTPAdapter(
            max_retries=Retry(
                total=2,
                backoff_factor=0.3,
                status_forcelist=(500, 502, 503, 504),
            ),
        )
        session = requests.Session()
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.size_session = session
    return session


def _head_size(url: str) -> tuple[str, int | None]:
    """Return (url, content_length_or_None) via HTTP HEAD."""
    import requests

    try:
        # allow_redirects is explicit: requests defaults it to False for HEAD,
        # while the urlopen() this replaced followed redirects.
        resp = _size_session().head(
            url,
            allow_redirects=True,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
        cl = resp.headers.get("Content-Length")
        return url, int(cl) if cl else None
    except (requests.RequestException, ValueError):  # ValueError: junk Content-Length
        return url, None


def query_remote_sizes(
    urls: list[str], *, max_workers: int = 8, console: Console | None = None,
) -> dict[str, int | None]:
    """Query Content-Length for multiple URLs in parallel.

    The progress bar draws on *console*; without one there is no bar (#49).

    Connections are kept alive per worker thread, so *max_workers* is also the
    number of TLS handshakes performed. Raising it is not automatically
    faster: the ESA archive's handshakes slow down measurably when several
    are opened at once (median 1.3 s serial vs 3.3 s at 8-way concurrency).
    """
    out: dict[str, int | None] = {}
    with _progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
        BarColumn(), TextColumn("{task.completed}/{task.total} files"),
        console=console, transient=True,
    ) as progress:
        task_id = progress.add_task("Querying sizes", total=len(urls))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_head_size, u): u for u in urls}
            for future in as_completed(futures):
                url, size = future.result()
                out[url] = size
                progress.advance(task_id)
    return out


class SizeCache:
    """Server sizes of kernel URLs, reused until the next calendar day (#56).

    ``skd outdated`` and ``skd update`` ask the server for the size of every kernel of every tracked
    metakernel. The answers rarely change within a day, so they are kept in a
    small JSON file, ``{url: [size, "YYYY-MM-DD"]}``. The file lives beside the
    database, never inside it: the dry run opens the database read-only (#42).

    An entry from an earlier day is never used and is dropped on the next save.
    A URL whose request returned no size is not stored, so it is asked again. A
    missing or unreadable file counts as empty.

    Parameters
    ----------
    path : Path
        The JSON file.
    refresh : bool, default False
        Ignore the stored sizes; the fresh answers are still saved.
    today : str | None, default None
        ISO date that counts as today (for tests). The local date otherwise.
    """

    def __init__(self, path: Path, *, refresh: bool = False, today: str | None = None):
        import datetime
        import json

        self.path = Path(path)
        self.refresh = refresh
        self.reused = 0  # sizes answered from the file, counted by the caller
        self.asked = 0  # sizes that went to the server
        self.today = today or datetime.date.today().isoformat()
        try:
            raw = json.loads(self.path.read_text())
            self._entries = {
                url: (int(size), day) for url, (size, day) in raw.items()
                if day == self.today
            }
        except (OSError, ValueError, TypeError, AttributeError):
            self._entries = {}

    def lookup(self, urls: list[str]) -> dict[str, int]:
        """Today's stored size of each URL that has one (none with ``refresh``)."""
        if self.refresh:
            return {}
        return {u: self._entries[u][0] for u in urls if u in self._entries}

    def store(self, sizes: dict[str, int | None]) -> None:
        """Remember the answered sizes under today's date and write the file.

        A failed write is ignored: it only costs the next run its cache.
        """
        import json
        import os
        import tempfile

        for url, size in sizes.items():
            if size is not None:
                self._entries[url] = (size, self.today)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump({u: [s, d] for u, (s, d) in sorted(self._entries.items())}, f)
            os.replace(tmp, self.path)
        except OSError:
            pass


def download_kernel(
    url: str, dest: Path, *, progress: Progress | None = None,
    task_id: int | None = None, expected_hash: str | None = None,
) -> tuple[Path, str]:
    """Download a single kernel file to *dest*, hashing as we go.

    Creates parent directories as needed. If *progress* and *task_id*
    are given, updates the progress bar with bytes written. Returns
    ``(dest, sha256_hex)`` — the SHA-256 is computed in the same
    streaming pass as the file write, so the caller can trust it
    matches the bytes that landed on disk without a second read pass.

    If *expected_hash* is provided, the streamed hash is compared
    against it and an IOError is raised on mismatch (C4: detects
    in-transit corruption or proxy/CDN mangling when an external
    checksum is known a priori). The partial file is removed.

    Raises IOError if the download is incomplete (bytes written does not
    match Content-Length), if zero bytes are received, or if
    *expected_hash* was given and does not match.
    """
    import hashlib
    import os
    import tempfile

    dest.parent.mkdir(parents=True, exist_ok=True)
    bytes_written = 0
    hasher = hashlib.sha256()
    # C9: download to a temp file in the SAME directory, then os.replace()
    # it into place. A plain open(dest, "wb") FOLLOWS a symlink at `dest`
    # and overwrites the file it points to — so when dedup has left a
    # symlink there (alias → canonical kernel), the download silently
    # corrupts the shared canonical file with this kernel's bytes (only
    # caught later by register_file's hash check). Writing a fresh temp +
    # atomic replace swaps the symlink entry itself, so every download
    # always lands as its own independent real file.
    fd, tmp_name = tempfile.mkstemp(
        dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp",
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            with urllib.request.urlopen(url, timeout=CONNECT_TIMEOUT) as resp:
                content_length = resp.headers.get("Content-Length")
                expected_size = int(content_length) if content_length else None
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    hasher.update(chunk)
                    bytes_written += len(chunk)
                    if progress is not None and task_id is not None:
                        progress.advance(task_id, len(chunk))
        # Verify download completeness (Issue 4)
        if bytes_written == 0:
            raise IOError(
                f"Zero-byte download from {url}"
            )
        if expected_size is not None and bytes_written != expected_size:
            raise IOError(
                f"Incomplete download from {url}: "
                f"got {bytes_written} bytes, expected {expected_size}"
            )
        actual_hash = hasher.hexdigest()
        # C4: when caller passed an authoritative checksum, refuse to
        # accept a download whose streamed hash disagrees.
        if expected_hash is not None and actual_hash != expected_hash:
            raise IOError(
                f"Hash mismatch on download from {url}: got "
                f"{actual_hash[:16]}..., expected {expected_hash[:16]}..."
            )
        # C9: atomic, symlink-safe commit. Replaces a stale dedup symlink
        # at `dest` with this fresh real file instead of writing through it.
        os.replace(tmp, dest)
    except BaseException:
        # Clean up the temp file, on Ctrl+C too; leave any pre-existing
        # `dest` untouched.
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    return dest, actual_hash


def download_kernels_parallel(
    tasks: list[tuple[str, Path, str]],
    *,
    max_workers: int = 8,
    total_bytes: int | None = None,
    expected_hashes: dict[str, str] | None = None,
    console: Console | None = None,
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Download multiple kernels in parallel with a byte-level progress bar.

    The bar draws on *console*; without one there is no bar (#49).

    Args:
        tasks: List of (url, dest_path, filename) tuples.
        max_workers: Maximum concurrent downloads.
        total_bytes: Total expected bytes (for progress bar). If None,
            the bar counts files instead of bytes.
        expected_hashes: Optional mapping ``url -> sha256_hex``. When set
            and a URL is present, the streamed hash is checked against
            this value during download; mismatches abort that task.
            Use this to enforce manifest/published checksums (C4).

    Returns:
        ``(downloaded, warnings)`` — ``downloaded`` is a list of
        ``(dest_path, sha256_hex)`` tuples for every successful download.
    """
    if total_bytes and total_bytes > 0:
        columns = [
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
        ]
    else:
        columns = [
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} files"),
        ]

    downloaded: list[tuple[Path, str]] = []
    warnings: list[str] = []
    with _progress(*columns, console=console) as progress:
        if total_bytes and total_bytes > 0:
            pid = progress.add_task("Downloading", total=total_bytes)
        else:
            pid = progress.add_task("Downloading", total=len(tasks))

        def _do(
            task: tuple[str, Path, str],
        ) -> tuple[str, Path | None, str | None, str | None]:
            url, dest, filename = task
            try:
                exp = expected_hashes.get(url) if expected_hashes else None
                _, sha = download_kernel(
                    url, dest,
                    progress=progress if total_bytes else None,
                    task_id=pid if total_bytes else None,
                    expected_hash=exp,
                )
                if not total_bytes:
                    progress.advance(pid)
                return filename, dest, sha, None
            except urllib.error.HTTPError as e:
                # Issue 10: Classify HTTP errors by code (must be before OSError)
                if e.code in (403, 404, 410):
                    return filename, None, None, f"[FATAL] HTTP {e.code}: {e.reason}"
                elif e.code >= 500:
                    return filename, None, None, f"[RETRIABLE] HTTP {e.code}: {e.reason}"
                else:
                    return filename, None, None, f"[ERROR] HTTP {e.code}: {e.reason}"
            except urllib.error.URLError as e:
                # Network errors — potentially retriable
                return filename, None, None, f"[RETRIABLE] {e.reason}"
            except (IOError, OSError) as e:
                # Issue 10: Disk/IO problems — ERROR severity
                return filename, None, None, f"[ERROR] {e}"
            except http.client.HTTPException as e:  # e.g. IncompleteRead mid-stream
                return filename, None, None, f"[WARNING] {e}"

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_do, t): t for t in tasks}
            for future in as_completed(futures):
                fname, dest, sha, error = future.result()
                if error is None:
                    downloaded.append((dest, sha))
                else:
                    warnings.append(f"{fname}: {error}")

    return downloaded, warnings
