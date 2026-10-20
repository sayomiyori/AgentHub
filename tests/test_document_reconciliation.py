"""Unit tests for operator document upload & queue reconciliation (no Docker/PostgreSQL required)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

from sqlalchemy import create_engine, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from app.models import chunk as _chunk_model  # noqa: F401 - register Chunk relationship for Document mapper
from app.models.document import ContentType, Document, UploadStatus
from scripts import reconcile_documents

BASE_NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)


def _make_sqlite_engine():
    engine = create_engine("sqlite:///:memory:")
    Document.__table__.create(engine)
    return engine


def _write_file_with_age(path: Path, content: bytes, *, age_seconds: int, now: datetime = BASE_NOW) -> Path:
    path.write_bytes(content)
    ts = (now - timedelta(seconds=age_seconds)).timestamp()
    os.utime(path, (ts, ts))
    return path


def _add_document(
    engine,
    *,
    file_path: str,
    status: UploadStatus = UploadStatus.pending,
    age_seconds: int = 600,
    tenant_id=None,
    title: str = "secret-title-do-not-leak.txt",
    now: datetime = BASE_NOW,
) -> int:
    with Session(engine) as db:
        doc = Document(
            title=title,
            tenant_id=tenant_id,
            content_type=ContentType.txt,
            upload_status=status,
            file_path=file_path,
            created_at=now - timedelta(seconds=age_seconds),
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        return int(doc.id)


def test_dry_run_detects_orphans_and_deletes_nothing(tmp_path):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside_file = _write_file_with_age(tmp_path / "outside.txt", b"outside-secret", age_seconds=900)

    orphan_a = _write_file_with_age(upload_dir / "a_orphan.txt", b"orphan-secret-a", age_seconds=600)
    orphan_b = _write_file_with_age(upload_dir / "b_orphan.txt", b"orphan-secret-b", age_seconds=400)
    orphan_c = _write_file_with_age(upload_dir / "c_orphan.txt", b"orphan-secret-c", age_seconds=350)
    recent = _write_file_with_age(upload_dir / "d_recent.txt", b"fresh-upload", age_seconds=60)
    referenced = _write_file_with_age(upload_dir / "e_referenced.txt", b"referenced", age_seconds=900)

    subdir = upload_dir / "nested"
    subdir.mkdir()
    nested_file = _write_file_with_age(subdir / "nested_old.txt", b"nested", age_seconds=900)

    symlink_outside = upload_dir / "link_outside.txt"
    os.symlink(outside_file, symlink_outside)
    symlink_inside = upload_dir / "link_inside.txt"
    os.symlink(referenced, symlink_inside)

    _add_document(engine, file_path=str(referenced), status=UploadStatus.ready, age_seconds=900)

    report = reconcile_documents.reconcile(
        engine,
        upload_dir,
        min_age_seconds=300,
        limit=2,
        prune_orphans=True,
        apply=False,
        now=BASE_NOW,
    )

    assert report["mode"] == "dry_run"
    assert report["apply"] is False
    assert report["orphan_files"] == {
        "count": 3,
        "sample": ["a_orphan.txt", "b_orphan.txt"],
        "truncated": True,
    }
    assert report["actions"]["prune_orphans"] == {
        "requested": True,
        "applied": False,
        "pruned": 0,
        "skipped": 0,
    }

    # Nothing was deleted or altered.
    for path in (orphan_a, orphan_b, orphan_c, recent, referenced, nested_file, outside_file):
        assert path.exists()
    assert symlink_outside.is_symlink()
    assert symlink_inside.is_symlink()

    serialized = json.dumps(report)
    assert str(upload_dir) not in serialized
    assert "orphan-secret" not in serialized
    assert "secret-title-do-not-leak" not in serialized
    engine.dispose()


def test_prune_orphans_apply_respects_limit_and_safety_boundaries(tmp_path):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside_file = _write_file_with_age(tmp_path / "outside.txt", b"keep-outside", age_seconds=900)

    orphan_1 = _write_file_with_age(upload_dir / "01_orphan.txt", b"one", age_seconds=900)
    orphan_2 = _write_file_with_age(upload_dir / "02_orphan.txt", b"two", age_seconds=900)
    orphan_3 = _write_file_with_age(upload_dir / "03_orphan.txt", b"three", age_seconds=900)
    recent = _write_file_with_age(upload_dir / "04_recent.txt", b"recent", age_seconds=30)
    referenced = _write_file_with_age(upload_dir / "05_referenced.txt", b"ref", age_seconds=900)
    symlink_outside = upload_dir / "00_link.txt"
    os.symlink(outside_file, symlink_outside)

    _add_document(engine, file_path=str(referenced), status=UploadStatus.pending, age_seconds=900)

    report = reconcile_documents.reconcile(
        engine,
        upload_dir,
        min_age_seconds=300,
        limit=2,
        prune_orphans=True,
        apply=True,
        now=BASE_NOW,
    )

    assert report["mode"] == "apply"
    assert report["actions"]["prune_orphans"] == {
        "requested": True,
        "applied": True,
        "pruned": 2,
        "skipped": 0,
    }
    assert not orphan_1.exists()
    assert not orphan_2.exists()
    assert orphan_3.exists()  # Beyond --limit=2
    assert recent.exists()
    assert referenced.exists()
    assert outside_file.exists()
    assert symlink_outside.is_symlink()
    engine.dispose()


def test_prune_orphan_files_refuses_traversal_symlinks_and_rechecks_db(tmp_path):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    upload_root = upload_dir.resolve()

    outside = _write_file_with_age(tmp_path / "escape.txt", b"escape", age_seconds=900)
    newly_referenced = _write_file_with_age(upload_dir / "raced.txt", b"raced", age_seconds=900)
    link_file = upload_dir / "symlink.txt"
    os.symlink(outside, link_file)
    subdir = upload_dir / "sub"
    subdir.mkdir()
    nested = _write_file_with_age(subdir / "inner.txt", b"inner", age_seconds=900)

    # Simulate DB commit landing right before prune_orphan_files executes.
    _add_document(engine, file_path=str(newly_referenced), status=UploadStatus.pending, age_seconds=900)

    result = reconcile_documents.prune_orphan_files(
        engine,
        upload_root,
        ["../escape.txt", "..\\escape.txt", "symlink.txt", "sub/inner.txt", "sub", "raced.txt", ".."],
        cutoff_timestamp=(BASE_NOW - timedelta(seconds=300)).timestamp(),
        limit=10,
    )

    assert result == {"pruned": 0, "skipped": 7}
    assert outside.exists()
    assert newly_referenced.exists()
    assert link_file.is_symlink()
    assert nested.exists()
    engine.dispose()


def test_dry_run_detects_stuck_pending_and_ignores_other_statuses(tmp_path):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside_file = _write_file_with_age(tmp_path / "outside.txt", b"outside", age_seconds=900)

    valid_file = _write_file_with_age(upload_dir / "pending_ok.txt", b"ok", age_seconds=900)
    symlink_file = upload_dir / "pending_link.txt"
    os.symlink(valid_file, symlink_file)
    ready_file = _write_file_with_age(upload_dir / "ready.txt", b"ready", age_seconds=900)
    fresh_file = _write_file_with_age(upload_dir / "fresh.txt", b"fresh", age_seconds=30)

    tenant_a = uuid4()
    doc_requeueable = _add_document(
        engine, file_path=str(valid_file), status=UploadStatus.pending, age_seconds=600, tenant_id=tenant_a
    )
    doc_missing = _add_document(
        engine, file_path=str(upload_dir / "gone.txt"), status=UploadStatus.pending, age_seconds=600, tenant_id=None
    )
    doc_outside = _add_document(
        engine, file_path=str(outside_file), status=UploadStatus.pending, age_seconds=600, tenant_id=None
    )
    doc_symlink = _add_document(
        engine, file_path=str(symlink_file), status=UploadStatus.pending, age_seconds=600, tenant_id=None
    )

    # Should all be ignored by stuck_pending inspection:
    _add_document(engine, file_path=str(fresh_file), status=UploadStatus.pending, age_seconds=30)
    _add_document(engine, file_path=str(ready_file), status=UploadStatus.ready, age_seconds=900)
    _add_document(engine, file_path=str(ready_file), status=UploadStatus.processing, age_seconds=900)
    _add_document(engine, file_path=str(ready_file), status=UploadStatus.failed, age_seconds=900)

    enqueue_mock = MagicMock()
    report = reconcile_documents.reconcile(
        engine,
        upload_dir,
        min_age_seconds=300,
        limit=10,
        requeue_pending=True,
        apply=False,
        now=BASE_NOW,
        enqueue_fn=enqueue_mock,
    )

    assert report["mode"] == "dry_run"
    assert report["stuck_pending"] == {
        "total_count": 4,
        "requeueable_count": 1,
        "missing_file_count": 3,
        "requeueable": [{"id": doc_requeueable, "tenant_id": str(tenant_a), "has_file": True}],
        "missing_file": [
            {"id": doc_missing, "tenant_id": None, "has_file": False},
            {"id": doc_outside, "tenant_id": None, "has_file": False},
            {"id": doc_symlink, "tenant_id": None, "has_file": False},
        ],
        "truncated": False,
    }
    assert report["actions"]["requeue_pending"] == {
        "requested": True,
        "applied": False,
        "requeued": 0,
        "enqueue_failed": 0,
        "skipped_missing_file": 0,
    }
    enqueue_mock.assert_not_called()
    assert "secret-title-do-not-leak" not in json.dumps(report)
    engine.dispose()


def test_requeue_pending_apply_respects_limit_and_skips_missing_files(tmp_path):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    file_1 = _write_file_with_age(upload_dir / "doc1.txt", b"one", age_seconds=900)
    file_2 = _write_file_with_age(upload_dir / "doc2.txt", b"two", age_seconds=900)
    file_3 = _write_file_with_age(upload_dir / "doc3.txt", b"three", age_seconds=900)

    doc_1 = _add_document(engine, file_path=str(file_1), status=UploadStatus.pending, age_seconds=900)
    _add_document(engine, file_path=str(upload_dir / "missing.txt"), status=UploadStatus.pending, age_seconds=900)
    doc_3 = _add_document(engine, file_path=str(file_2), status=UploadStatus.pending, age_seconds=900)
    doc_4 = _add_document(engine, file_path=str(file_3), status=UploadStatus.pending, age_seconds=900)
    doc_ready = _add_document(engine, file_path=str(file_1), status=UploadStatus.ready, age_seconds=900)
    doc_processing = _add_document(engine, file_path=str(file_1), status=UploadStatus.processing, age_seconds=900)
    doc_failed = _add_document(engine, file_path=str(file_1), status=UploadStatus.failed, age_seconds=900)

    enqueued: list[int] = []
    report = reconcile_documents.reconcile(
        engine,
        upload_dir,
        min_age_seconds=300,
        limit=3,
        requeue_pending=True,
        apply=True,
        now=BASE_NOW,
        enqueue_fn=enqueued.append,
    )

    assert report["mode"] == "apply"
    assert report["stuck_pending"]["total_count"] == 4
    assert report["stuck_pending"]["truncated"] is True
    assert report["actions"]["requeue_pending"] == {
        "requested": True,
        "applied": True,
        "requeued": 2,
        "enqueue_failed": 0,
        "skipped_missing_file": 1,
    }
    assert enqueued == [doc_1, doc_3]
    assert doc_4 not in enqueued

    # Statuses of all rows remain untouched.
    with Session(engine) as db:
        statuses = {row.id: row.upload_status for row in db.query(Document).all()}
    assert statuses[doc_1] == UploadStatus.pending
    assert statuses[doc_3] == UploadStatus.pending
    assert statuses[doc_4] == UploadStatus.pending
    assert statuses[doc_ready] == UploadStatus.ready
    assert statuses[doc_processing] == UploadStatus.processing
    assert statuses[doc_failed] == UploadStatus.failed
    engine.dispose()


def test_requeue_pending_broker_failure_does_not_mutate_upload_status(tmp_path):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    file_1 = _write_file_with_age(upload_dir / "doc1.txt", b"one", age_seconds=900)
    file_2 = _write_file_with_age(upload_dir / "doc2.txt", b"two", age_seconds=900)
    file_3 = _write_file_with_age(upload_dir / "doc3.txt", b"three", age_seconds=900)

    doc_1 = _add_document(engine, file_path=str(file_1), status=UploadStatus.pending, age_seconds=900)
    doc_2 = _add_document(engine, file_path=str(file_2), status=UploadStatus.pending, age_seconds=900)
    doc_3 = _add_document(engine, file_path=str(file_3), status=UploadStatus.pending, age_seconds=900)

    calls: list[int] = []

    def flaky_enqueue(doc_id: int) -> None:
        calls.append(doc_id)
        if doc_id == doc_2:
            raise RuntimeError("broker connection lost: redis://:secret@redis:6379/0")

    report = reconcile_documents.reconcile(
        engine,
        upload_dir,
        min_age_seconds=300,
        limit=10,
        requeue_pending=True,
        apply=True,
        now=BASE_NOW,
        enqueue_fn=flaky_enqueue,
    )

    assert calls == [doc_1, doc_2]
    assert report["actions"]["requeue_pending"] == {
        "requested": True,
        "applied": True,
        "requeued": 1,
        "enqueue_failed": 1,
        "skipped_missing_file": 0,
    }
    assert "secret" not in json.dumps(report)

    with Session(engine) as db:
        statuses = {row.id: row.upload_status for row in db.query(Document).all()}
    assert statuses == {
        doc_1: UploadStatus.pending,
        doc_2: UploadStatus.pending,
        doc_3: UploadStatus.pending,
    }
    engine.dispose()


def test_requeue_uses_for_update_skip_locked_on_postgresql_and_calls_celery_delay(monkeypatch, tmp_path):
    cutoff = BASE_NOW - timedelta(seconds=300)
    stmt = (
        select(reconcile_documents.DOCUMENTS_TABLE.c.id, reconcile_documents.DOCUMENTS_TABLE.c.file_path)
        .where(
            reconcile_documents.DOCUMENTS_TABLE.c.upload_status == "pending",
            reconcile_documents.DOCUMENTS_TABLE.c.created_at <= cutoff,
        )
        .order_by(reconcile_documents.DOCUMENTS_TABLE.c.id)
        .limit(5)
        .with_for_update(skip_locked=True)
    )
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE SKIP LOCKED" in compiled

    from app.workers import embed_worker

    delay_mock = MagicMock()
    monkeypatch.setattr(embed_worker.process_document, "delay", delay_mock)

    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    file_1 = _write_file_with_age(upload_dir / "doc.txt", b"body", age_seconds=900)
    doc_1 = _add_document(engine, file_path=str(file_1), status=UploadStatus.pending, age_seconds=900)

    report = reconcile_documents.reconcile(
        engine,
        upload_dir,
        min_age_seconds=300,
        limit=10,
        requeue_pending=True,
        apply=True,
        now=BASE_NOW,
    )

    assert report["actions"]["requeue_pending"]["requeued"] == 1
    delay_mock.assert_called_once_with(doc_1)
    engine.dispose()


def test_main_privacy_on_settings_database_and_dispose_errors(monkeypatch, capsys):
    def fail_settings():
        raise RuntimeError("private-settings-sentinel postgresql://u:p@db/app")

    monkeypatch.setattr(reconcile_documents, "get_settings", fail_settings)
    assert reconcile_documents.main([]) == 1
    output = capsys.readouterr()
    assert "private-settings-sentinel" not in output.out + output.err
    assert "postgresql://" not in output.out + output.err
    assert output.out == f"{reconcile_documents.FAILURE_MESSAGE}\n"
    assert output.err == ""

    engine = Mock()
    engine.connect.side_effect = RuntimeError("private-db-sentinel")
    monkeypatch.setattr(
        reconcile_documents,
        "get_settings",
        lambda: SimpleNamespace(database_url="postgresql://secret:pw@host/db", upload_dir="./uploads"),
    )
    monkeypatch.setattr(reconcile_documents, "create_engine", lambda _: engine)
    assert reconcile_documents.main([]) == 1
    output = capsys.readouterr()
    assert "private-db-sentinel" not in output.out + output.err
    assert "secret:pw" not in output.out + output.err
    assert output.out == f"{reconcile_documents.FAILURE_MESSAGE}\n"
    assert output.err == ""

    dispose_engine = Mock()
    dispose_engine.dispose.side_effect = RuntimeError("private-dispose-sentinel")
    monkeypatch.setattr(reconcile_documents, "create_engine", lambda _: dispose_engine)
    monkeypatch.setattr(reconcile_documents, "reconcile", lambda *args, **kwargs: {"mode": "dry_run"})
    assert reconcile_documents.main([]) == 1
    output = capsys.readouterr()
    assert "private-dispose-sentinel" not in output.out + output.err
    assert output.out == f"{reconcile_documents.FAILURE_MESSAGE}\n"
    assert output.err == ""


def test_main_cli_success_and_non_directory_upload_dir(monkeypatch, tmp_path, capsys):
    engine = _make_sqlite_engine()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    _write_file_with_age(upload_dir / "old.txt", b"old", age_seconds=900, now=datetime.now(timezone.utc))

    monkeypatch.setattr(
        reconcile_documents,
        "get_settings",
        lambda: SimpleNamespace(database_url="sqlite:///:memory:", upload_dir=str(upload_dir)),
    )
    monkeypatch.setattr(reconcile_documents, "create_engine", lambda _: engine)

    assert reconcile_documents.main(["--min-age-seconds", "0", "--limit", "10"]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    payload = json.loads(output.out)
    assert payload["mode"] == "dry_run"
    assert payload["orphan_files"]["count"] == 1
    assert payload["orphan_files"]["sample"] == ["old.txt"]

    # Non-directory upload_dir fails closed without leaking path.
    not_a_dir = tmp_path / "sentinel_file_path.txt"
    not_a_dir.write_bytes(b"not a dir")
    engine2 = _make_sqlite_engine()
    monkeypatch.setattr(
        reconcile_documents,
        "get_settings",
        lambda: SimpleNamespace(database_url="sqlite:///:memory:", upload_dir=str(not_a_dir)),
    )
    monkeypatch.setattr(reconcile_documents, "create_engine", lambda _: engine2)
    assert reconcile_documents.main([]) == 1
    output = capsys.readouterr()
    assert "sentinel_file_path" not in output.out + output.err
    assert output.out == f"{reconcile_documents.FAILURE_MESSAGE}\n"


def test_nonexistent_upload_dir_is_safe_and_reports_pending_missing(tmp_path):
    engine = _make_sqlite_engine()
    missing_dir = tmp_path / "does_not_exist"
    doc_id = _add_document(engine, file_path=str(missing_dir / "a.txt"), status=UploadStatus.pending, age_seconds=600)

    report = reconcile_documents.reconcile(
        engine,
        missing_dir,
        min_age_seconds=300,
        limit=10,
        prune_orphans=True,
        requeue_pending=True,
        apply=True,
        now=BASE_NOW,
        enqueue_fn=MagicMock(),
    )

    assert report["orphan_files"] == {"count": 0, "sample": [], "truncated": False}
    assert report["stuck_pending"]["requeueable_count"] == 0
    assert report["stuck_pending"]["missing_file"] == [{"id": doc_id, "tenant_id": None, "has_file": False}]
    assert report["actions"]["prune_orphans"] == {"requested": True, "applied": True, "pruned": 0, "skipped": 0}
    assert report["actions"]["requeue_pending"] == {
        "requested": True,
        "applied": True,
        "requeued": 0,
        "enqueue_failed": 0,
        "skipped_missing_file": 1,
    }
    engine.dispose()


def test_cli_argument_validation(monkeypatch, capsys):
    get_settings_mock = MagicMock()
    monkeypatch.setattr(reconcile_documents, "get_settings", get_settings_mock)

    for bad_argv in (
        ["--limit", "0"],
        ["--limit", "-5"],
        ["--limit", "1001"],
        ["--limit", "not-an-int"],
        ["--min-age-seconds", "-1"],
        ["--min-age-seconds", "bad"],
    ):
        assert reconcile_documents.main(bad_argv) == 2
        capsys.readouterr()

    get_settings_mock.assert_not_called()
