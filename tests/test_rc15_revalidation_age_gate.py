"""rc15: the pre-submit snapshot refresh only runs when it can pay for itself.

Apply mode used to re-collect the whole aggregate snapshot before every submit,
even when the plan was one second old. That refresh makes the decision fresher
by exactly the delay between the plan becoming ready and the submit, while
postponing the submit by one full collection, so below ``age > 2 * c`` it
submits on data of the same age it replaced (design:
wbalancer-v1/DESIGN-REVALIDATION-AGE-GATE-2026-12-08.md).

Measured on an 18-host / 784-VM production aggregate: a collection takes ~30 s,
and the operator answered the prompt in ~4 s.
"""
import time
from types import SimpleNamespace as NS

import pytest

import compute_maintenance.application.migrations as MIG
import compute_maintenance.config as C
from compute_maintenance.domain.plan_context import PlanContext

# The production numbers above: 30 s to collect, so the break-even is 60 s.
COLLECTION = 30.0


def ctx(age, collection_seconds=COLLECTION, **extra):
    """A planning context whose snapshot is ``age`` seconds old."""
    return PlanContext(aggregate="agg", hosts_in_agg=["src", "dst"],
                       exclude_unready_hosts=True,
                       collected_at=time.time() - age,
                       collection_seconds=collection_seconds, **extra)


def cfg(always_refresh=False, **extra):
    return NS(revalidation_always_refresh=always_refresh, **extra)


# ------------------------------------------------------------------ break-even
@pytest.mark.parametrize("age, refresh", [
    (30.2, False),   # -y: the plan became ready 0.2 s ago
    (34.0, False),   # operator answered in 4 s (the real run)
    (59.0, False),   # just below break-even
    (61.0, True),    # just above: the delay now exceeds the collection cost
    (330.0, True),   # operator walked away for five minutes
])
def test_refresh_only_once_the_delay_exceeds_the_collection_cost(age, refresh):
    assert MIG.revalidation_refresh_needed(cfg(), ctx(age)) is refresh


def test_break_even_scales_with_the_cluster_not_a_fixed_constant():
    """A small cluster collects in 2 s, so its break-even is 4 s, not 60 s."""
    assert MIG.revalidation_refresh_needed(cfg(), ctx(3.0, collection_seconds=2.0)) is False
    assert MIG.revalidation_refresh_needed(cfg(), ctx(5.0, collection_seconds=2.0)) is True


# ------------------------------------------------------------------- fail safe
def test_unknown_collection_cost_keeps_the_unconditional_refresh():
    assert MIG.revalidation_refresh_needed(cfg(), ctx(1.0, collection_seconds=None)) is True


def test_context_without_a_timestamp_keeps_the_unconditional_refresh():
    state = PlanContext(aggregate="agg", collection_seconds=COLLECTION)
    assert MIG.revalidation_refresh_needed(cfg(), state) is True


def test_config_without_the_key_keeps_the_unconditional_refresh():
    """An older cfg object (or a test double) must not silently opt in."""
    assert MIG.revalidation_refresh_needed(NS(), ctx(1.0)) is True


def test_escape_hatch_restores_the_old_behaviour():
    assert MIG.revalidation_refresh_needed(cfg(always_refresh=True), ctx(1.0)) is True


def test_a_slow_collection_still_refreshes_before_the_hard_age_gate():
    """With c=70 the break-even would be 140 s, past the submit gate at 120 s;
    the 90 s ceiling takes over so the run is not lost to "snapshot expired"."""
    assert 2 * 70.0 > C.SUBMIT_MAX_SNAPSHOT_AGE
    assert MIG.revalidation_refresh_needed(cfg(), ctx(100.0, collection_seconds=70.0)) is True
    assert C.REVALIDATION_FORCE_REFRESH_AGE < C.SUBMIT_MAX_SNAPSHOT_AGE


def test_the_gate_is_off_by_default_in_a_real_config(monkeypatch, tmp_path):
    conf = tmp_path / "w.conf"
    conf.write_text("PROMETHEUS_QUERY_URL=http://p:9090\nPROMETHEUS_NODE_JOB=n\n"
                    "PROMETHEUS_LIBVIRT_JOB=l\n", encoding="utf-8")
    monkeypatch.delenv("REVALIDATION_ALWAYS_REFRESH", raising=False)
    assert C.LoadbalancerConfig.load_config(str(conf)).revalidation_always_refresh is False


def test_the_escape_hatch_is_readable_from_the_environment(monkeypatch, tmp_path):
    conf = tmp_path / "w.conf"
    conf.write_text("PROMETHEUS_QUERY_URL=http://p:9090\nPROMETHEUS_NODE_JOB=n\n"
                    "PROMETHEUS_LIBVIRT_JOB=l\n", encoding="utf-8")
    monkeypatch.setenv("REVALIDATION_ALWAYS_REFRESH", "true")
    assert C.LoadbalancerConfig.load_config(str(conf)).revalidation_always_refresh is True


# -------------------------------------------------- wiring in execute_migration_step
@pytest.fixture
def step_harness(monkeypatch, tmp_path):
    """execute_migration_step with every cloud edge faked, counting snapshots."""
    from compute_maintenance.adapters.cooldown import CooldownStore
    from compute_maintenance.application.recovery import MigrationJournal

    run = NS(snapshots=0, submitted=[], events=[])

    def evaluate(*_a, **_k):
        run.snapshots += 1
        return ctx(0.0, has_valid_move=True,
                   all_vm_names={"vm": "web-1"},
                   all_vm_details={"vm": {"vcpus": 2, "cpu_pct": 10.0,
                                          "ram_gb": 4.0, "ram_pct": 50.0}},
                   host_cpu_pct={"src": 60.0, "dst": 20.0},
                   host_ram_pct={"src": 50.0, "dst": 40.0},
                   host_cores={"src": 32, "dst": 32},
                   host_ram={"src": 256.0, "dst": 256.0})

    class Rejected(Exception):
        status_code = 409   # a definitive Nova rejection: no monitoring needed

    class Nova:
        compute = None

        def server_migrations(self, _vm):
            return []

        def migrations(self, **_q):
            return []

        def server_actions(self, _vm):
            return []

        def live_migrate_server(self, server, host, **_kw):
            run.submitted.append((server, host))
            raise Rejected("409 Conflict")   # definitive: keeps the test short

    nova = Nova()
    nova.compute = nova
    run.nova = nova

    monkeypatch.setattr(MIG._snapshot, "evaluate_aggregate_state", evaluate)
    monkeypatch.setattr(MIG, "validate_migration_step", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(MIG._report, "append_migration_event", run.events.append)

    run.step = NS(vm_id="vm", src_host="src", dst_host="dst", vcpus=2,
                  vm_ram_gb=4.0, reason="test")
    run.plan = NS(plan_type="direct", steps=[run.step], improvement=1.0)
    run.cfg = lambda **kw: NS(
        cooldown_store=CooldownStore(str(tmp_path / "cool.json")),
        migration_journal=MigrationJournal(str(tmp_path / "operations"), 360),
        **kw)
    run.state = lambda age: ctx(
        age, has_valid_move=True,
        all_vm_names={"vm": "web-1"},
        all_vm_details={"vm": {"vcpus": 2, "cpu_pct": 10.0, "ram_gb": 4.0, "ram_pct": 50.0}},
        host_cpu_pct={"src": 60.0, "dst": 20.0}, host_ram_pct={"src": 50.0, "dst": 40.0},
        host_cores={"src": 32, "dst": 32}, host_ram={"src": 256.0, "dst": 256.0})
    return run


def test_a_fresh_plan_submits_without_re_collecting_the_snapshot(step_harness):
    h = step_harness
    MIG.execute_migration_step(h.cfg(revalidation_always_refresh=False), h.nova,
                               h.state(34.0), h.step, h.plan, 1)
    assert h.snapshots == 0, "the refresh ran although the plan was only 4 s past ready"
    assert h.submitted == [("vm", "dst")], "the migration was not submitted"


def test_an_old_plan_still_re_collects_before_submitting(step_harness):
    h = step_harness
    MIG.execute_migration_step(h.cfg(revalidation_always_refresh=False), h.nova,
                               h.state(330.0), h.step, h.plan, 1)
    assert h.snapshots == 1
    assert h.submitted == [("vm", "dst")]


def test_the_escape_hatch_re_collects_even_for_a_fresh_plan(step_harness):
    h = step_harness
    MIG.execute_migration_step(h.cfg(revalidation_always_refresh=True), h.nova,
                               h.state(34.0), h.step, h.plan, 1)
    assert h.snapshots == 1


def test_skipping_the_refresh_keeps_the_hard_age_gate(step_harness):
    """A plan past SUBMIT_MAX_SNAPSHOT_AGE is refused, never submitted: the
    ceiling forces a refresh first, and that refresh is what the gate sees."""
    h = step_harness
    MIG.execute_migration_step(h.cfg(revalidation_always_refresh=False), h.nova,
                               h.state(200.0), h.step, h.plan, 1)
    assert h.snapshots == 1, "a 200 s old plan must not be submitted unrefreshed"
    assert h.submitted == [("vm", "dst")], "the forced refresh should have made it submittable"


def test_skipping_the_refresh_still_runs_the_targeted_checks(step_harness, monkeypatch):
    """The cheap per-step validation is what the gate must never remove."""
    h = step_harness
    calls = []
    monkeypatch.setattr(MIG, "validate_migration_step",
                        lambda *a, **k: (calls.append(1), (True, "ok"))[1])
    MIG.execute_migration_step(h.cfg(revalidation_always_refresh=False), h.nova,
                               h.state(34.0), h.step, h.plan, 1)
    assert h.snapshots == 0 and calls == [1]


def test_skipping_the_refresh_keeps_the_planning_verdict_on_events(step_harness):
    """A refreshed context plans nothing and needs borrowed labels; the planning
    context is already the right one, so event_labels must stay unset."""
    h = step_harness
    state = h.state(34.0)
    MIG.execute_migration_step(h.cfg(revalidation_always_refresh=False), h.nova,
                               state, h.step, h.plan, 1)
    assert state.event_labels is None
