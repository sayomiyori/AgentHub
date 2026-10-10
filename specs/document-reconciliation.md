# Document Upload & Queue Reconciliation

Provide an operator-only command (`python -m scripts.reconcile_documents`) to
inspect and explicitly reconcile uncertain document upload outcomes recorded in
`docs/ERRORS.md` ("2026-10-27: Uncertain document acknowledgements"):

- An uncertain database commit acknowledgement may leave an orphan file in
  `settings.upload_dir` with no corresponding `documents` row.
- An uncertain queue acknowledgement may leave a committed `documents` row in
  `upload_status = pending` whose worker task was never queued.

## Contract

1. **Read-only by default**: Running without mutation flags, or passing
   `--prune-orphans` / `--requeue-pending` without `--apply`, performs a
   dry-run inspection only. No files are unlinked, no database rows are
   modified, and no Celery tasks are enqueued.
2. **Explicit opt-in mutations**: Mutations run only when `--apply` is combined
   with `--prune-orphans` and/or `--requeue-pending`. No silent automatic
   retries of ambiguous external effects occur during request handling or
   read-only inspection.
3. **Strict path containment**:
   - Orphan scanning inspects only direct regular files inside
     `Path(settings.upload_dir).resolve()`. Symlinks and subdirectories are
     ignored and never followed or unlinked.
   - A document's `file_path` counts as present (`has_file: true`) only when it
     refers to an existing regular non-symlink file whose resolved path lies
     strictly inside `Path(settings.upload_dir).resolve()`.
   - `--prune-orphans --apply` re-queries database-referenced file paths and
     re-verifies path containment, regular-file status, non-symlink status, and
     age immediately before unlinking each candidate.
4. **Boundedness & concurrency safety**:
   - `--min-age-seconds` (default `300`, minimum `0`) excludes recently written
     files (`mtime > now - min_age_seconds`) and recently created pending rows
     (`created_at > now - min_age_seconds`) to avoid racing active uploads.
   - `--limit` (default `100`, range `1..1000`) caps output samples and mutation
     batch sizes.
   - Read-only inspection on PostgreSQL runs inside a `REPEATABLE READ READ ONLY`
     transaction with a `30s` local `statement_timeout`.
   - `--requeue-pending --apply` selects up to `--limit` eligible `pending` rows
     with `SELECT ... FOR UPDATE SKIP LOCKED` (with a `30s` local
     `statement_timeout` on PostgreSQL), verifies file containment inside
     `upload_dir.resolve()`, and calls `process_document.delay(doc.id)` one by
     one. It never mutates `ready`, `processing`, or `failed` rows, and never
     overwrites `upload_status`. On the first broker enqueue failure it records
     `enqueue_failed` and stops immediately so row locks are released promptly.
5. **Privacy & fail-closed CLI**:
   - JSON output includes only aggregate counts, bounded orphan basenames (never
     full host paths or file contents), and bounded pending document entries
     (`id`, `tenant_id` string or `null`, `has_file` bool — never titles or file
     contents).
   - Unexpected runtime or cleanup failures are caught in `main()`, print a
     single static failure message without database URLs, credentials, paths, or
     raw exception details, and return exit code `1`.
   - Invalid CLI arguments fail before touching the database or filesystem and
     return exit code `2`.
