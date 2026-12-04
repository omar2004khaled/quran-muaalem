"""Zero-waste Hugging Face Parquet HTTP Range reader and single-row audio fetcher.

Reads Parquet footers, schemas, and selective non-audio columns via coalesced
HTTP Range requests without downloading full Parquet shards, and fetches
individual audio rows on demand from single row groups in memory.
"""

from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import get_token, hf_hub_url
from requests.adapters import HTTPAdapter

DATASET_REPO_ID = "obadx/muaalem-annotated-v3"
DEFAULT_TAIL_BYTES = 131072
DEFAULT_TIMEOUT = 45
MAX_RETRIES = 5

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a thread-local requests.Session with pooled connections."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def _auth_headers() -> dict[str, str]:
    """Return Authorization header from local Hugging Face login if available."""
    token = get_token()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


class SparseHTTPFile(io.RawIOBase):
    """Seekable read-only file backed by pre-fetched sparse byte ranges."""

    def __init__(self, size: int, segments: Iterable[tuple[int, bytes]]) -> None:
        super().__init__()
        self._size = int(size)
        self._pos = 0
        # Sort and merge overlapping/adjacent segments for fast binary/linear lookup.
        raw = sorted(((int(s), bytes(d)) for s, d in segments if d), key=lambda x: x[0])
        merged: list[tuple[int, int, bytes]] = []
        for s, d in raw:
            e = s + len(d)
            if not merged:
                merged.append((s, e, d))
            else:
                ps, pe, pd = merged[-1]
                if s <= pe:
                    if e > pe:
                        overlap = pe - s
                        merged[-1] = (ps, e, pd + d[overlap:])
                else:
                    merged.append((s, e, d))
        self._segments = merged

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position: {new_pos}")
        self._pos = new_pos
        return self._pos

    def tell(self) -> int:
        return self._pos

    def readinto(self, b) -> int:
        if self._pos >= self._size:
            return 0
        n = len(b)
        end = min(self._pos + n, self._size)
        ln = end - self._pos
        if ln <= 0:
            return 0
        for s, e, data in self._segments:
            if s <= self._pos and end <= e:
                off = self._pos - s
                b[:ln] = data[off : off + ln]
                self._pos = end
                return ln
        raise IOError(f"Requested unfetched byte range [{self._pos}, {end}) of size {self._size}")


def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    allow_redirects: bool = True,
    timeout: int = DEFAULT_TIMEOUT,
) -> requests.Response:
    """Execute HTTP request with exponential backoff on transient failures."""
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = sess.request(
                method,
                url,
                headers=headers,
                allow_redirects=allow_redirects,
                timeout=timeout,
            )
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                wait = min(30.0, (2**attempt) * 1.0)
                time.sleep(wait)
                last_err = requests.HTTPError(f"HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            return resp
        except requests.HTTPError:
            raise
        except requests.RequestException as exc:
            last_err = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(min(30.0, (2**attempt) * 1.0))
    raise RuntimeError(f"HTTP {method} failed after {MAX_RETRIES} retries: {type(last_err).__name__}") from last_err


def resolve_parquet_url(rfilename: str, repo_id: str = DATASET_REPO_ID) -> tuple[str, int]:
    """Resolve direct CDN URL and exact Content-Length for a dataset file."""
    hub_url = hf_hub_url(repo_id, rfilename, repo_type="dataset")
    resp = _request_with_retry("HEAD", hub_url, headers=_auth_headers(), allow_redirects=True)
    file_size = int(resp.headers["Content-Length"])
    return resp.url, file_size


def _fetch_range(direct_url: str, start: int, end_exclusive: int) -> bytes:
    """Fetch [start, end_exclusive) byte range from resolved CDN URL."""
    headers = {"Range": f"bytes={start}-{end_exclusive - 1}"}
    resp = _request_with_retry("GET", direct_url, headers=headers, allow_redirects=True)
    if resp.status_code == 200 and (start > 0 or end_exclusive < len(resp.content)):
        return resp.content[start:end_exclusive]
    return resp.content


def fetch_parquet_footer(
    rfilename: str,
    repo_id: str = DATASET_REPO_ID,
    tail_bytes: int = DEFAULT_TAIL_BYTES,
) -> tuple[pq.ParquetFile, str, int, int, bytes, int]:
    """Fetch only the Parquet footer and return (ParquetFile, direct_url, file_size, footer_start, tail, bytes_fetched)."""
    direct_url, file_size = resolve_parquet_url(rfilename, repo_id=repo_id)
    bytes_fetched = 0
    start = max(0, file_size - tail_bytes)
    tail = _fetch_range(direct_url, start, file_size)
    bytes_fetched += len(tail)
    if len(tail) < 8 or tail[-4:] != b"PAR1":
        raise ValueError(f"Invalid Parquet footer magic in {rfilename}")
    footer_len = int.from_bytes(tail[-8:-4], "little")
    needed = footer_len + 8
    if needed > len(tail):
        start = max(0, file_size - needed)
        tail = _fetch_range(direct_url, start, file_size)
        bytes_fetched += len(tail)
    footer_start = file_size - len(tail)
    sparse = SparseHTTPFile(file_size, [(0, b"PAR1"), (footer_start, tail)])
    pf = pq.ParquetFile(sparse)
    return pf, direct_url, file_size, footer_start, tail, bytes_fetched


def coalesce_ranges(ranges: list[tuple[int, int]], max_gap: int = 16384) -> list[tuple[int, int]]:
    """Sort and coalesce adjacent/nearby [start, end) byte ranges."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + max_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _column_chunk_span(col_meta, max_end: int) -> tuple[int, int]:
    """Return [start, end) byte span covering all pages of a Parquet column chunk."""
    offsets = [
        off
        for off in (
            getattr(col_meta, "dictionary_page_offset", None),
            getattr(col_meta, "data_page_offset", None),
        )
        if off is not None and off > 0
    ]
    if not offsets:
        offsets = [int(col_meta.file_offset)]
    start = min(offsets)
    end = min(max_end, start + int(col_meta.total_compressed_size))
    return start, end


def inspect_parquet_footer_summary(rfilename: str, repo_id: str = DATASET_REPO_ID) -> dict:
    """Inspect schema, row counts, and compressed column byte breakdown without fetching data."""
    pf, _, file_size, _, _, bytes_fetched = fetch_parquet_footer(rfilename, repo_id=repo_id)
    md = pf.metadata
    col_compressed: dict[str, int] = {}
    col_uncompressed: dict[str, int] = {}
    col_compression_codec: dict[str, str] = {}
    for rg_i in range(md.num_row_groups):
        rg = md.row_group(rg_i)
        for c_i in range(rg.num_columns):
            col = rg.column(c_i)
            name = col.path_in_schema
            col_compressed[name] = col_compressed.get(name, 0) + int(col.total_compressed_size)
            col_uncompressed[name] = col_uncompressed.get(name, 0) + int(col.total_uncompressed_size)
            col_compression_codec[name] = str(col.compression)

    arrow_fields = [
        {"name": field.name, "type": str(field.type), "nullable": field.nullable}
        for field in pf.schema_arrow
    ]
    return {
        "rfilename": rfilename,
        "file_size_bytes": file_size,
        "num_rows": int(md.num_rows),
        "num_row_groups": int(md.num_row_groups),
        "footer_bytes_fetched": bytes_fetched,
        "arrow_schema": arrow_fields,
        "column_compressed_bytes": col_compressed,
        "column_uncompressed_bytes": col_uncompressed,
        "column_compression_codec": col_compression_codec,
    }


def _clip_ranges_before_tail(ranges: list[tuple[int, int]], tail_start: int) -> list[tuple[int, int]]:
    """Drop or clip byte ranges already covered by the pre-fetched tail segment."""
    clipped: list[tuple[int, int]] = []
    for s, e in ranges:
        if s >= tail_start:
            continue
        ce = min(e, tail_start)
        if ce > s:
            clipped.append((s, ce))
    return clipped


def read_parquet_columns_remote(
    rfilename: str,
    columns: list[str],
    repo_id: str = DATASET_REPO_ID,
    max_workers: int = 8,
    add_rg_coords: bool = True,
) -> tuple[pa.Table, dict]:
    """Read selected top-level columns of a remote Parquet file via HTTP Range requests."""
    pf, direct_url, file_size, footer_start, tail, bytes_fetched = fetch_parquet_footer(
        rfilename, repo_id=repo_id
    )
    md = pf.metadata
    want_set = set(columns)
    available_cols = [f.name for f in pf.schema_arrow]
    selected_cols = [c for c in columns if c in available_cols]

    raw_ranges: list[tuple[int, int]] = []
    for rg_i in range(md.num_row_groups):
        rg = md.row_group(rg_i)
        rg_spans: list[tuple[int, int]] = []
        for c_i in range(rg.num_columns):
            col = rg.column(c_i)
            root = col.path_in_schema.split(".")[0]
            if root in want_set:
                rg_spans.append(_column_chunk_span(col, file_size))
        if rg_spans:
            raw_ranges.extend(coalesce_ranges(rg_spans, max_gap=32768))

    fetch_plan = coalesce_ranges(_clip_ranges_before_tail(raw_ranges, footer_start), max_gap=32768)

    def _download(rng: tuple[int, int]) -> tuple[int, bytes]:
        s, e = rng
        try:
            data = _fetch_range(direct_url, s, e)
        except RuntimeError:
            # Refresh CDN URL in case signed redirect expired, then retry once.
            fresh_url, _ = resolve_parquet_url(rfilename, repo_id=repo_id)
            data = _fetch_range(fresh_url, s, e)
        return s, data

    segments: list[tuple[int, bytes]] = [(0, b"PAR1"), (footer_start, tail)]
    if fetch_plan:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fetched = list(pool.map(_download, fetch_plan))
        for s, d in fetched:
            bytes_fetched += len(d)
            segments.append((s, d))

    sparse = SparseHTTPFile(file_size, segments)
    pf_loaded = pq.ParquetFile(sparse)

    if not add_rg_coords:
        tbl = pf_loaded.read(columns=selected_cols)
    else:
        rg_tables: list[pa.Table] = []
        for rg_i in range(md.num_row_groups):
            sub = pf_loaded.read_row_group(rg_i, columns=selected_cols)
            n_rows = sub.num_rows
            sub = sub.append_column(
                "row_group_idx", pa.array([rg_i] * n_rows, type=pa.int32())
            )
            sub = sub.append_column(
                "row_in_rg", pa.array(list(range(n_rows)), type=pa.int32())
            )
            rg_tables.append(sub)
        tbl = pa.concat_tables(rg_tables)

    stats = {
        "rfilename": rfilename,
        "file_size_bytes": file_size,
        "bytes_transferred": bytes_fetched,
        "num_rows": tbl.num_rows,
        "num_row_groups": md.num_row_groups,
        "num_http_range_requests": len(fetch_plan) + 1,
    }
    return tbl, stats


def fetch_rows_with_audio_from_rg(
    rfilename: str,
    row_group_idx: int,
    row_indices: list[int],
    extra_columns: list[str] | None = None,
    repo_id: str = DATASET_REPO_ID,
) -> tuple[dict[int, dict], dict]:
    """Fetch audio and optional extra columns for specific rows in one row group."""
    pf, direct_url, file_size, footer_start, tail, bytes_fetched = fetch_parquet_footer(
        rfilename, repo_id=repo_id
    )
    md = pf.metadata
    if row_group_idx < 0 or row_group_idx >= md.num_row_groups:
        raise IndexError(f"row_group_idx={row_group_idx} out of range ({md.num_row_groups})")

    want_cols = ["audio"] + [c for c in (extra_columns or []) if c != "audio"]
    want_set = set(want_cols)
    rg = md.row_group(row_group_idx)
    spans: list[tuple[int, int]] = []
    for c_i in range(rg.num_columns):
        col = rg.column(c_i)
        if col.path_in_schema.split(".")[0] in want_set:
            spans.append(_column_chunk_span(col, file_size))
    fetch_plan = coalesce_ranges(_clip_ranges_before_tail(spans, footer_start), max_gap=32768)

    segments: list[tuple[int, bytes]] = [(0, b"PAR1"), (footer_start, tail)]
    for s, e in fetch_plan:
        data = _fetch_range(direct_url, s, e)
        bytes_fetched += len(data)
        segments.append((s, data))

    sparse = SparseHTTPFile(file_size, segments)
    pf_loaded = pq.ParquetFile(sparse)
    rg_tbl = pf_loaded.read_row_group(row_group_idx, columns=want_cols)
    cols_py = {col_name: rg_tbl.column(col_name).to_pylist() for col_name in want_cols}

    out: dict[int, dict] = {}
    for idx in row_indices:
        item = cols_py["audio"][idx]
        rec = {
            "audio_bytes": item.get("bytes") if isinstance(item, dict) else item,
            "audio_path": item.get("path") if isinstance(item, dict) else None,
        }
        for col_name in want_cols:
            if col_name != "audio":
                rec[col_name] = cols_py[col_name][idx]
        out[idx] = rec

    stats = {
        "rfilename": rfilename,
        "row_group_idx": row_group_idx,
        "rows_requested": len(row_indices),
        "file_size_bytes": file_size,
        "bytes_transferred": bytes_fetched,
    }
    return out, stats


def fetch_rows_audio_from_rg(
    rfilename: str,
    row_group_idx: int,
    row_indices: list[int],
    repo_id: str = DATASET_REPO_ID,
) -> tuple[dict[int, tuple[bytes, str | None]], dict]:
    """Fetch audio bytes for specific row_in_rg indices inside one row group only."""
    rows_map, stats = fetch_rows_with_audio_from_rg(
        rfilename=rfilename,
        row_group_idx=row_group_idx,
        row_indices=row_indices,
        extra_columns=None,
        repo_id=repo_id,
    )
    out = {idx: (val["audio_bytes"], val["audio_path"]) for idx, val in rows_map.items()}
    return out, stats


def fetch_single_row_audio(
    rfilename: str,
    row_group_idx: int,
    row_in_rg: int,
    repo_id: str = DATASET_REPO_ID,
) -> tuple[bytes, str | None, dict]:
    """Fetch audio bytes and optional path for a single row via one row group range."""
    rows_map, stats = fetch_rows_audio_from_rg(
        rfilename=rfilename,
        row_group_idx=row_group_idx,
        row_indices=[row_in_rg],
        repo_id=repo_id,
    )
    audio_bytes, audio_path = rows_map[row_in_rg]
    return audio_bytes, audio_path, stats
