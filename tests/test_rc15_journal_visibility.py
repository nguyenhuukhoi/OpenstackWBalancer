"""A stuck migration journal must be visible before a run changes anything.

Production, 2026-12-20: an intent left open on 2026-12-09 refused the first
submit of a drain on an unrelated host. The dry-run had reported the drain
feasible, because nothing outside the real submit path ever read the journal,
and the entry could not be reconciled because Nova reported the migration as
failed while the server sat on the destination.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from compute_maintenance.application.recovery import MigrationJournal
from compute_maintenance.application.stages import StageActions
from tests.test_production_contracts import Clock


def _journal_with_failed_move(tmp_path, server_host):
    """An intent a -> b whose only Nova row failed; the server is on server_host."""
    clock = Clock()
    journal = MigrationJournal(tmp_path, clock=clock, sleeper=clock.sleep)
    journal.begin(NS(vm_id="vm", src_host="a", dst_host="b"), set(), global_max_id=0)
    compute = NS(get_server=lambda _: {"status": "ERROR", "hypervisor_hostname": server_host},
                 server_migrations=lambda _: [],
                 migrations=lambda **_: [{"id": 7, "status": "error",
                                          "migration_type": "live-migration"}])
    return journal, NS(compute=compute)


def test_failed_move_that_reached_the_destination_closes_the_journal(tmp_path):
    journal, conn = _journal_with_failed_move(tmp_path, server_host="b")
    outcome, detail = journal.classify_pending(conn)
    assert outcome == "failed"
    assert "destination b" in detail
    assert journal.reconcile(conn) == "failed"
    assert journal.state.data["pending"] is None


def test_failed_move_on_a_third_host_is_still_unprovable(tmp_path):
    journal, conn = _journal_with_failed_move(tmp_path, server_host="c")
    outcome, detail = journal.classify_pending(conn)
    assert outcome is None
    assert "neither source nor destination" in detail


def test_failed_move_left_on_the_source_still_closes_as_failed(tmp_path):
    journal, conn = _journal_with_failed_move(tmp_path, server_host="a")
    outcome, detail = journal.classify_pending(conn)
    assert outcome == "failed"
    assert "on source" in detail


def _write_journal(tmp_path, pending):
    path = Path(tmp_path) / "operations"
    path.mkdir(parents=True, exist_ok=True)
    (path / "migration-journal.json").write_text(json.dumps(
        {"schema_version": 1, "pending": pending, "last_completion": 1000}), encoding="utf-8")
    return str(path / "migration-journal.json")


def _preflight_runner(journal_file, monkeypatch):
    import compute_maintenance.paths as paths
    monkeypatch.setattr(paths, "JOURNAL_FILE", journal_file)
    return StageActions()


def test_preflight_reports_an_open_journal_entry(tmp_path, monkeypatch):
    path = _write_journal(tmp_path, {"operation_id": "op1", "vm_id": "vm-9",
                                     "src_host": "a", "dst_host": "b",
                                     "preexisting_ids": [], "submitted_at": 1000})
    runner = _preflight_runner(path, monkeypatch)
    problems = runner.pending_migration_problems()
    assert len(problems) == 1
    assert "vm-9" in problems[0] and "a" in problems[0] and "b" in problems[0]


def test_preflight_is_quiet_when_nothing_is_pending(tmp_path, monkeypatch):
    path = _write_journal(tmp_path, None)
    assert _preflight_runner(path, monkeypatch).pending_migration_problems() == []


def test_preflight_is_quiet_without_a_journal(tmp_path, monkeypatch):
    missing = str(Path(tmp_path) / "operations" / "migration-journal.json")
    assert _preflight_runner(missing, monkeypatch).pending_migration_problems() == []


def test_preflight_reports_an_unreadable_journal_without_rewriting_it(tmp_path, monkeypatch):
    path = Path(tmp_path) / "operations"
    path.mkdir(parents=True, exist_ok=True)
    file = path / "migration-journal.json"
    file.write_text("{not json", encoding="utf-8")
    problems = _preflight_runner(str(file), monkeypatch).pending_migration_problems()
    assert len(problems) == 1 and "cannot be read" in problems[0]
    assert file.read_text(encoding="utf-8") == "{not json"
