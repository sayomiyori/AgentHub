"""Operator reconciliation tool for orphan document uploads and stuck pending rows."""

from __future__ import annotations

import argparse
import json
import os
import stat
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Column, DateTime, Enum, Integer, MetaData, String, Table, Uuid, create_engine, func, select, text
from sqlalchemy.engine import Connection, Engine

from app.config import get_settings

DEFAULT_MIN_AGE_SECONDS = 300
DEFAULT_LIMIT = 100
MIN_LIMIT = 1
MAX_LIMIT = 1000
STATEMENT_TIMEOUT = "30s"
FAILURE_MESSAGE = "Document reconciliation failed; no result is available."

_METADATA = MetaData()
DOCUMENTS_TABLE = Table(
    "documents",
    _METADATA,
    Column("id", Integer, primary_key=True),
    Column("tenant_id", Uuid(as_uuid=True), nullable=True),
    Column("upload_status", Enum("pending", "processing", "ready", "failed", name="uploadstatus"), nullable=False),
    Column("file_path", String(512), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


def _normalize_path_key(path: Path) -> str:
    return os.path.normcase(str(path))


def _resolve_upload_root(upload_dir: str | Path) -> Path | None:
    raw = Path(upload_dir)
    if not raw.exists() and not raw.is_symlink():
        return None
    resolved = raw.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError("Configured upload_dir is not a directory")
    return resolved


def _is_direct_regular_child(candidate: Path, upload_root: Path) -> tuple[bool, os.stat_result | None, Path | None]:
    try:
        st = os.lstat(candidate)
    except OSError:
        return False, None, None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False, None, None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return False, None, None
    if resolved.parent != upload_root or not resolved.is_relative_to(upload_root):
        return False, None, None
    return True, st, resolved


def _document_has_safe_file(file_path: str, upload_root: Path | None) -> bool:
    if upload_root is None or not file_path or "\x00" in file_path:
        return False
    candidate = Path(file_path)
    try:
        st = os.lstat(candidate)
    except (OSError, ValueError):
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, ValueError):
        return False
    return resolved != upload_root and resolved.is_relative_to(upload_root)


def _configure_readonly_snapshot(connection: Connection) -> None:
    if connection.dialect.name == "postgresql":
        connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
        connection.execute(text(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'"))


def _configure_write_timeout(connection: Connection) -> None:
    if connection.dialect.name == "postgresql":
        connection.execute(text(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'"))


def _load_referenced_path_keys(connection: Connection) -> set[str]:
    referenced: set[str] = set()
    rows = connection.execution_options(stream_results=True).execute(select(DOCUMENTS_TABLE.c.file_path))
    for (raw_path,) in rows:
        if not raw_path or "\x00" in raw_path:
            continue
        try:
            resolved = Path(raw_path).resolve(strict=False)
        except (OSError, ValueError):
            continue
        referenced.add(_normalize_path_key(resolved))
    return referenced


def _scan_orphan_filenames(
    upload_root: Path | None,
    referenced_keys: set[str],
    cutoff_timestamp: float,
) -> list[str]:
    if upload_root is None:
        return []
    orphans: list[str] = []
    with os.scandir(upload_root) as entries:
        for entry in entries:
            candidate = upload_root / entry.name
            is_valid, st, resolved = _is_direct_regular_child(candidate, upload_root)
            if not is_valid or st is None or resolved is None:
                continue
            if st.st_mtime > cutoff_timestamp:
                continue
            if _normalize_path_key(resolved) in referenced_keys:
                continue
            orphans.append(entry.name)
    orphans.sort()
    return orphans


def enqueue_document(document_id: int) -> None:
    from app.workers.embed_worker import process_document

    process_document.delay(document_id)


def prune_orphan_files(
    engine: Engine,
    upload_root: Path | None,
    candidate_names: list[str],
    *,
    cutoff_timestamp: float,
    limit: int,
) -> dict[str, int]:
    pruned = 0
    skipped = 0
    if upload_root is None or not candidate_names:
        return {"pruned": pruned, "skipped": skipped}

    with engine.connect() as connection:
        _configure_readonly_snapshot(connection)
        referenced_keys = _load_referenced_path_keys(connection)

    for name in candidate_names[:limit]:
        # Refuse any path separators, traversal segments, or empty names.
        if not name or name in {".", ".."} or Path(name).name != name or "/" in name or "\\" in name:
            skipped += 1
            continue
        candidate = upload_root / name
        is_valid, st, resolved = _is_direct_regular_child(candidate, upload_root)
        if not is_valid or st is None or resolved is None:
            skipped += 1
            continue
        if st.st_mtime > cutoff_timestamp:
            skipped += 1
            continue
        if _normalize_path_key(resolved) in referenced_keys:
            skipped += 1
            continue
        try:
            candidate.unlink()
        except FileNotFoundError:
            skipped += 1
            continue
        pruned += 1

    return {"pruned": pruned, "skipped": skipped}


def requeue_stuck_pending(
    engine: Engine,
    upload_root: Path | None,
    *,
    cutoff: datetime,
    limit: int,
    enqueue_fn: Callable[[int], None] | None = None,
) -> dict[str, int]:
    enqueue = enqueue_fn or enqueue_document
    requeued = 0
    enqueue_failed = 0
    skipped_missing_file = 0

    stmt = (
        select(DOCUMENTS_TABLE.c.id, DOCUMENTS_TABLE.c.file_path)
        .where(
            DOCUMENTS_TABLE.c.upload_status == "pending",
            DOCUMENTS_TABLE.c.created_at <= cutoff,
        )
        .order_by(DOCUMENTS_TABLE.c.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )

    with engine.begin() as connection:
        _configure_write_timeout(connection)
        rows = connection.execute(stmt).all()
        for doc_id, file_path in rows:
            if not _document_has_safe_file(file_path, upload_root):
                skipped_missing_file += 1
                continue
            try:
                enqueue(int(doc_id))
            except Exception:
                # Never overwrite upload_status on uncertain broker outcome; release locks promptly.
                enqueue_failed += 1
                break
            requeued += 1

    return {
        "requeued": requeued,
        "enqueue_failed": enqueue_failed,
        "skipped_missing_file": skipped_missing_file,
    }


def reconcile(
    engine: Engine,
    upload_dir: str | Path,
    *,
    min_age_seconds: int = DEFAULT_MIN_AGE_SECONDS,
    limit: int = DEFAULT_LIMIT,
    prune_orphans: bool = False,
    requeue_pending: bool = False,
    apply: bool = False,
    now: datetime | None = None,
    enqueue_fn: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    if min_age_seconds < 0:
        raise ValueError("min_age_seconds must be >= 0")
    if not (MIN_LIMIT <= limit <= MAX_LIMIT):
        raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}")

    current_time = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    cutoff = current_time - timedelta(seconds=min_age_seconds)
    cutoff_timestamp = cutoff.timestamp()
    upload_root = _resolve_upload_root(upload_dir)

    with engine.connect() as connection:
        _configure_readonly_snapshot(connection)
        referenced_keys = _load_referenced_path_keys(connection)

        pending_total = int(
            connection.execute(
                select(func.count())
                .select_from(DOCUMENTS_TABLE)
                .where(
                    DOCUMENTS_TABLE.c.upload_status == "pending",
                    DOCUMENTS_TABLE.c.created_at <= cutoff,
                )
            ).scalar_one()
        )
        pending_rows = connection.execute(
            select(DOCUMENTS_TABLE.c.id, DOCUMENTS_TABLE.c.tenant_id, DOCUMENTS_TABLE.c.file_path)
            .where(
                DOCUMENTS_TABLE.c.upload_status == "pending",
                DOCUMENTS_TABLE.c.created_at <= cutoff,
            )
            .order_by(DOCUMENTS_TABLE.c.id)
            .limit(limit)
        ).all()

    orphan_names = _scan_orphan_filenames(upload_root, referenced_keys, cutoff_timestamp)

    requeueable: list[dict[str, Any]] = []
    missing_file: list[dict[str, Any]] = []
    for doc_id, tenant_id, file_path in pending_rows:
        has_file = _document_has_safe_file(file_path, upload_root)
        entry = {
            "id": int(doc_id),
            "tenant_id": str(tenant_id) if tenant_id is not None else None,
            "has_file": has_file,
        }
        if has_file:
            requeueable.append(entry)
        else:
            missing_file.append(entry)

    prune_applied = bool(prune_orphans and apply)
    requeue_applied = bool(requeue_pending and apply)

    prune_result = {"pruned": 0, "skipped": 0}
    if prune_applied:
        prune_result = prune_orphan_files(
            engine,
            upload_root,
            orphan_names,
            cutoff_timestamp=cutoff_timestamp,
            limit=limit,
        )

    requeue_result = {"requeued": 0, "enqueue_failed": 0, "skipped_missing_file": 0}
    if requeue_applied:
        requeue_result = requeue_stuck_pending(
            engine,
            upload_root,
            cutoff=cutoff,
            limit=limit,
            enqueue_fn=enqueue_fn,
        )

    mode = "apply" if (prune_applied or requeue_applied) else "dry_run"
    return {
        "mode": mode,
        "apply": bool(apply),
        "min_age_seconds": min_age_seconds,
        "limit": limit,
        "orphan_files": {
            "count": len(orphan_names),
            "sample": orphan_names[:limit],
            "truncated": len(orphan_names) > limit,
        },
        "stuck_pending": {
            "total_count": pending_total,
            "requeueable_count": len(requeueable),
            "missing_file_count": len(missing_file),
            "requeueable": requeueable,
            "missing_file": missing_file,
            "truncated": pending_total > limit,
        },
        "actions": {
            "prune_orphans": {
                "requested": bool(prune_orphans),
                "applied": prune_applied,
                **prune_result,
            },
            "requeue_pending": {
                "requested": bool(requeue_pending),
                "applied": requeue_applied,
                **requeue_result,
            },
        },
    }


def _parse_limit(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be an integer") from exc
    if not (MIN_LIMIT <= value <= MAX_LIMIT):
        raise argparse.ArgumentTypeError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}")
    return value


def _parse_min_age(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("min-age-seconds must be an integer") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("min-age-seconds must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.reconcile_documents",
        description="Inspect and explicitly reconcile orphan upload files and stuck pending documents.",
    )
    parser.add_argument(
        "--min-age-seconds",
        type=_parse_min_age,
        default=DEFAULT_MIN_AGE_SECONDS,
        help=f"Minimum file/document age in seconds (default: {DEFAULT_MIN_AGE_SECONDS}, min: 0).",
    )
    parser.add_argument(
        "--limit",
        type=_parse_limit,
        default=DEFAULT_LIMIT,
        help=f"Maximum items sampled or acted upon (default: {DEFAULT_LIMIT}, range: {MIN_LIMIT}..{MAX_LIMIT}).",
    )
    parser.add_argument(
        "--prune-orphans",
        action="store_true",
        help="Prune confirmed orphan files when combined with --apply (dry-run without --apply).",
    )
    parser.add_argument(
        "--requeue-pending",
        action="store_true",
        help="Requeue eligible stuck pending documents when combined with --apply (dry-run without --apply).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply selected mutation modes. Without this flag no changes are performed.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    engine: Engine | None = None
    report: dict[str, Any] | None = None
    try:
        settings = get_settings()
        engine = create_engine(settings.database_url)
        report = reconcile(
            engine,
            upload_dir=settings.upload_dir,
            min_age_seconds=args.min_age_seconds,
            limit=args.limit,
            prune_orphans=args.prune_orphans,
            requeue_pending=args.requeue_pending,
            apply=args.apply,
        )
    except Exception:
        report = None
    finally:
        if engine is not None:
            try:
                engine.dispose()
            except Exception:
                report = None

    if report is None:
        print(FAILURE_MESSAGE)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
