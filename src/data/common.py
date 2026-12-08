"""Shared paths, HTTP session, snapshot handling and small helpers for data pulls."""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import threading
from pathlib import Path

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
DOCS = ROOT / "docs"
CONFIG_PATH = ROOT / "config" / "project.yaml"
SNAPSHOT_FILE = RAW / "CURRENT_SNAPSHOT"

USER_AGENT = "AAA_Stuff_Translation research (github.com/Arigoldberg8/AAA_Stuff_Translation)"

_thread_local = threading.local()


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def parse_seasons(text: str) -> list[int]:
    """'2020-2026' -> [2020..2026]; '2023,2025' -> [2023, 2025]."""
    seasons: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            seasons.extend(range(int(a), int(b) + 1))
        elif part:
            seasons.append(int(part))
    return sorted(set(seasons))


def get_snapshot(requested: str | None = None) -> str:
    """Return the snapshot date shared by every step 0 pull.

    The first pull writes data/raw/CURRENT_SNAPSHOT; later pulls (even on later
    days) reuse it so the whole raw dataset lives under one dated snapshot.
    Pass an explicit date to start a new snapshot.
    """
    if requested:
        dt.date.fromisoformat(requested)  # validate
        SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_FILE.write_text(requested + "\n")
        return requested
    if SNAPSHOT_FILE.exists():
        return SNAPSHOT_FILE.read_text().strip()
    snap = dt.date.today().isoformat()
    SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_FILE.write_text(snap + "\n")
    return snap


def make_session(total_retries: int = 6, backoff: float = 2.0) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=total_retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def thread_session() -> requests.Session:
    """One session per worker thread."""
    if not hasattr(_thread_local, "session"):
        _thread_local.session = make_session()
    return _thread_local.session


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_gz(path: Path, data: bytes) -> None:
    """Atomic gzip write: never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb") as f:
        f.write(data)
    tmp.replace(path)


def read_gz(path: Path) -> bytes:
    with gzip.open(path, "rb") as f:
        return f.read()


_manifest_lock = threading.Lock()


def append_manifest(manifest_path: Path, record: dict) -> None:
    record = {"logged_at": dt.datetime.now().isoformat(timespec="seconds"), **record}
    with _manifest_lock:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def md_table(df, floatfmt: str = "{:.3f}", max_rows: int | None = None) -> str:
    """Minimal DataFrame -> Markdown table (avoids a tabulate dependency)."""
    import pandas as pd

    if max_rows is not None:
        df = df.head(max_rows)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):  # itertuples keeps each column's own type
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            elif v is None or (not isinstance(v, str) and pd.isna(v)):
                cells.append("")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
