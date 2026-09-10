"""Databento download and chunked DBN reading with environment-only credentials and hash-verified raw files."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ..io import sha256_file, write_json


def api_key() -> str:
    value = os.environ.get("DATABENTO_API_KEY")
    if not value:
        raise RuntimeError("DATABENTO_API_KEY is not set in the environment")
    return value


def _download(client: Any, request: dict[str, Any], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, suffix=".dbn.zst")
    os.close(descriptor)
    os.unlink(temporary)
    try:
        client.timeseries.get_range(path=temporary, **request)
        if not os.path.exists(temporary) or os.path.getsize(temporary) == 0:
            raise RuntimeError(f"empty Databento download for {target.name}")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def download_day(day: str, cfg: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    import databento as db

    manifest_path = raw_dir / "raw_manifest.json"
    mbo, definition = raw_dir / "mbo.dbn.zst", raw_dir / "definition.dbn.zst"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if sha256_file(mbo) != manifest["mbo_sha256"] or sha256_file(definition) != manifest["definition_sha256"]:
            raise RuntimeError(f"raw file hash mismatch for {day}")
        return manifest
    if mbo.exists() or definition.exists():
        raise RuntimeError(f"partial raw files exist for {day}; remove them before downloading again")

    client = db.Historical(api_key())
    session = cfg["session"]
    common = {"dataset": cfg["dataset"], "symbols": [cfg["symbol"]], "stype_in": cfg["stype_in"]}
    _download(client, {**common, "schema": "mbo", "start": f"{day}T{session['download_start_utc']}Z",
                       "end": f"{day}T{session['rth_close_utc']}Z"}, mbo)
    next_day = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
    _download(client, {**common, "schema": "definition", "start": day, "end": next_day}, definition)

    definitions = db.DBNStore.from_file(definition).to_df().reset_index()
    symbols = sorted(set(definitions.get("raw_symbol", pd.Series(dtype=str)).astype(str)))
    if cfg["contract"] not in symbols:
        raise RuntimeError(f"{day}: continuous symbol resolved to {symbols}, expected {cfg['contract']}")
    manifest = {"trading_date": day, "contract": cfg["contract"], "raw_symbols": symbols,
                "mbo_sha256": sha256_file(mbo), "definition_sha256": sha256_file(definition),
                "mbo_bytes": mbo.stat().st_size}
    write_json(manifest_path, manifest)
    return manifest


def iter_mbo_chunks(path: Path, chunk_records: int) -> Iterator[pd.DataFrame]:
    import databento as db

    if chunk_records <= 0:
        raise ValueError("chunk_records must be positive")
    for chunk in db.DBNStore.from_file(path).to_df(count=chunk_records, map_symbols=False):
        yield chunk.reset_index()
