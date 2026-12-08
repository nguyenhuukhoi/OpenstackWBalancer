"""rc15: one Prometheus key, `PROMETHEUS_URL`, holding the base URL.

The balancer used to take the full query endpoint while rolling-maint took the
base, and the runner never read the balancer's key at all, so the same
Prometheus was configured twice in two spellings. Copying one into the other
produced `.../api/v1/query/api/v1/query`, a 404, and a blocked run (design:
wbalancer-v1/DESIGN-PROMETHEUS-URL-UNIFY-2026-12-09.md).

The decisive test here is test_an_existing_config_file_queries_the_same_url:
every deployed wbalancer.conf spells the old key, and a regression would only
surface at the next cron run, in production.
"""
from types import SimpleNamespace as NS

import pytest

import compute_maintenance.config as C
import compute_maintenance.cli.maintain as MAINT

BASE = "http://prometheus.test:9090"
JOBS = dict(prometheus_node_job="node", prometheus_libvirt_job="libvirt")


def write_conf(tmp_path, **keys):
    lines = ["PROMETHEUS_NODE_JOB=node", "PROMETHEUS_LIBVIRT_JOB=libvirt"]
    lines += [f"{k}={v}" for k, v in keys.items()]
    path = tmp_path / "wbalancer.conf"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


# ------------------------------------------------------------- normalisation
@pytest.mark.parametrize("given", [
    BASE,                                   # the new spelling
    BASE + "/",                             # trailing slash
    BASE + "/api/v1/query",                 # every config written before this change
    BASE + "/api/v1/query/",
    "  " + BASE + "/api/v1/query  ",        # copied out of a config file
])
def test_both_spellings_reduce_to_the_same_base(given):
    assert C.prometheus_base_url(given) == BASE


def test_a_path_prefix_is_kept():
    """Prometheus behind a reverse proxy or a VictoriaMetrics-style prefix."""
    assert C.prometheus_base_url("https://gw/metrics/api/v1/query") == "https://gw/metrics"


@pytest.mark.parametrize("empty", [None, "", "   ", "/"])
def test_an_empty_value_stays_empty(empty):
    assert C.prometheus_base_url(empty) == ""


# ------------------------------------------------- no deployed config changes
def test_an_existing_config_file_queries_the_same_url(monkeypatch, tmp_path):
    """The whole backward-compatibility promise, in one assertion."""
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    conf = write_conf(tmp_path, PROMETHEUS_QUERY_URL=BASE + "/api/v1/query")
    cfg = C.LoadbalancerConfig.load_config(conf)
    assert cfg.prometheus_query_url == BASE + "/api/v1/query"
    assert cfg.prometheus_url == BASE


def test_the_new_key_produces_the_identical_query_url(monkeypatch, tmp_path):
    monkeypatch.delenv("PROMETHEUS_QUERY_URL", raising=False)
    conf = write_conf(tmp_path, PROMETHEUS_URL=BASE)
    cfg = C.LoadbalancerConfig.load_config(conf)
    assert cfg.prometheus_query_url == BASE + "/api/v1/query"
    assert cfg.prometheus_url == BASE


def test_the_new_key_wins_when_both_are_present(monkeypatch, tmp_path):
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    monkeypatch.delenv("PROMETHEUS_QUERY_URL", raising=False)
    conf = write_conf(tmp_path, PROMETHEUS_URL=BASE,
                      PROMETHEUS_QUERY_URL="http://stale:9090/api/v1/query")
    assert C.LoadbalancerConfig.load_config(conf).prometheus_url == BASE


def test_the_obsolete_key_is_accepted_with_a_warning(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    conf = write_conf(tmp_path, PROMETHEUS_QUERY_URL=BASE + "/api/v1/query")
    with caplog.at_level("WARNING"):
        C.LoadbalancerConfig.load_config(conf)
    assert any("PROMETHEUS_QUERY_URL is the obsolete spelling" in r.message for r in caplog.records)


def test_the_new_key_warns_about_nothing(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("PROMETHEUS_QUERY_URL", raising=False)
    conf = write_conf(tmp_path, PROMETHEUS_URL=BASE)
    with caplog.at_level("WARNING"):
        C.LoadbalancerConfig.load_config(conf)
    assert not any("obsolete spelling" in r.message for r in caplog.records)


def test_neither_key_still_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    monkeypatch.delenv("PROMETHEUS_QUERY_URL", raising=False)
    with pytest.raises(C._errors.ConfigError, match="PROMETHEUS_URL is required"):
        C.LoadbalancerConfig.load_config(write_conf(tmp_path))


def test_the_constructor_accepts_either_keyword():
    assert C.LoadbalancerConfig(prometheus_url=BASE, **JOBS).prometheus_query_url \
        == C.LoadbalancerConfig(prometheus_query_url=BASE + "/api/v1/query", **JOBS).prometheus_query_url


# ------------------------------------------------------ the targets endpoint
def test_the_targets_endpoint_is_built_from_either_spelling(monkeypatch):
    import compute_maintenance.adapters.prometheus as P
    seen = []

    class Response:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"data": {"activeTargets": []}}

    def fake_get(url, **_kw):
        seen.append(url)
        return Response()

    monkeypatch.setattr(P.requests, "get", fake_get)
    monkeypatch.setattr(P, "_SCRAPE_INTERVAL_CACHE", {})
    P.get_scrape_interval_seconds(BASE + "/api/v1/query", "node")
    P.get_scrape_interval_seconds(BASE, "other-job")
    assert seen == [BASE + "/api/v1/targets", BASE + "/api/v1/targets"]


# ------------------------------------------------------- rolling-maint reuse
def test_the_runner_reuses_the_balancer_url(monkeypatch, tmp_path):
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    conf = write_conf(tmp_path, PROMETHEUS_QUERY_URL=BASE + "/api/v1/query")
    args = MAINT.parse_args(["--profile", "p.yaml", "--wlb-config", conf, "compute-03"])
    assert args.prom_url == BASE
    assert args.prom_url_explicit is False


def test_an_explicit_url_wins_and_is_normalised(tmp_path):
    conf = write_conf(tmp_path, PROMETHEUS_URL="http://from-config:9090")
    args = MAINT.parse_args(["--profile", "p.yaml", "--wlb-config", conf,
                             "--prom-url", BASE + "/api/v1/query", "compute-03"])
    assert args.prom_url == BASE, "pasting the config value must not double the path"
    assert args.prom_url_explicit is True


def test_a_config_without_the_key_leaves_the_runner_as_before(tmp_path):
    args = MAINT.parse_args(["--profile", "p.yaml", "--wlb-config", write_conf(tmp_path),
                             "compute-03"])
    assert args.prom_url is None and args.prom_url_explicit is False


def test_an_unreadable_config_does_not_stop_the_runner(tmp_path):
    args = MAINT.parse_args(["--profile", "p.yaml",
                             "--wlb-config", str(tmp_path / "nope.conf"), "compute-03"])
    assert args.prom_url is None


# ------------------------------------- explicit requires, derived is optional
def _runner(explicit):
    from compute_maintenance.application.stages import StageActions
    stages = StageActions.__new__(StageActions)
    stages.args = NS(prom_url=BASE, prom_url_explicit=explicit)
    return stages


def _no_targets(stages, monkeypatch):
    monkeypatch.setattr(type(stages), "prom_snapshot", type(stages).prom_snapshot)
    import compute_maintenance.application.stages as S

    class Payload:
        @staticmethod
        def read():
            return b'{"status":"success","data":{"result":[]}}'

    monkeypatch.setattr(S.json, "load", lambda _fh: {"status": "success", "data": {"result": []}})

    class Opener:
        def open(self, *_a, **_k):
            import contextlib
            return contextlib.nullcontext(Payload())
    monkeypatch.setattr(S.urllib.request, "build_opener", lambda *_a, **_k: Opener())


def test_an_explicit_url_stops_a_host_without_targets(monkeypatch):
    from compute_maintenance.domain.maintenance_errors import StepFailed
    stages = _runner(explicit=True)
    _no_targets(stages, monkeypatch)
    with pytest.raises(StepFailed, match="no Prometheus health targets"):
        stages.prom_snapshot("compute-03")


def test_a_derived_url_only_warns_and_skips_the_check(monkeypatch, caplog):
    stages = _runner(explicit=False)
    _no_targets(stages, monkeypatch)
    with caplog.at_level("WARNING"):
        assert stages.prom_snapshot("compute-03") == {}
    assert any("skipping the Prometheus health check" in r.message for r in caplog.records)
