"""rc14: optional OpenSearch failure-cause lookup (display-only, fail-open)."""

from datetime import datetime
from types import SimpleNamespace as NS
from unittest import mock

import pytest

import compute_maintenance.adapters.log_search as log_search
import compute_maintenance.config as config
import compute_maintenance.domain.errors as errors


def make_cfg(**overrides):
    base = dict(
        opensearch_url="https://os.example:9200",
        opensearch_user="admin",
        opensearch_password="secret",
        opensearch_index_pattern="openstack-kolla-*",
        opensearch_timeout=5,
        opensearch_verify_tls=True,
    )
    base.update(overrides)
    return NS(**base)


WINDOW = (datetime(2026, 11, 12, 9, 52, 0), datetime(2026, 11, 12, 9, 53, 0))


def fake_response(hits):
    response = mock.Mock()
    response.json.return_value = {"hits": {"hits": hits}}
    response.raise_for_status.return_value = None
    return response


HIT = {"_source": {
    "@timestamp": "2026-11-12T09:52:57.123000000+07:00",
    "Hostname": "devstack03-dr-l0301",
    "programname": "nova-api",
    "log_level": "ERROR",
    "Payload": "  Schema failed to validate:\n nova.exception.ValidationError ",
}}


class TestDisabled:
    def test_empty_url_returns_nothing_and_never_calls_http(self):
        cfg = make_cfg(opensearch_url="")
        with mock.patch.object(log_search.requests, "post") as post:
            assert log_search.migration_failure_context(
                cfg, "vm-1", ("h1", "h2"), *WINDOW) == []
        post.assert_not_called()

    def test_config_without_opensearch_attrs_is_treated_as_disabled(self):
        assert log_search.migration_failure_context(
            NS(), "vm-1", ("h1", "h2"), *WINDOW) == []


class TestLookup:
    def test_vm_query_hits_are_formatted_and_returned(self):
        cfg = make_cfg()
        with mock.patch.object(log_search.requests, "post",
                               return_value=fake_response([HIT])) as post:
            lines = log_search.migration_failure_context(
                cfg, "vm-1", ("h1", "h2"), *WINDOW)
        assert lines == ["2026-11-12T09:52:57 devstack03-dr-l0301 nova-api ERROR: "
                         "Schema failed to validate: nova.exception.ValidationError"]
        assert post.call_count == 1
        url = post.call_args.args[0]
        body = post.call_args.kwargs["json"]
        assert url == "https://os.example:9200/openstack-kolla-*/_search"
        assert post.call_args.kwargs["auth"] == ("admin", "secret")
        assert post.call_args.kwargs["timeout"] == 5
        assert post.call_args.kwargs["verify"] is True
        musts = body["query"]["bool"]["must"]
        assert {"match_phrase": {"Payload": "vm-1"}} in musts
        assert {"terms": {"log_level.keyword": ["ERROR", "CRITICAL"]}} in musts

    def test_window_extends_before_and_after_the_migration(self):
        cfg = make_cfg()
        with mock.patch.object(log_search.requests, "post",
                               return_value=fake_response([HIT])) as post:
            log_search.migration_failure_context(cfg, "vm-1", ("h1", "h2"), *WINDOW)
        time_range = post.call_args.kwargs["json"]["query"]["bool"]["must"][0]
        bounds = time_range["range"]["@timestamp"]
        start_ms = int(WINDOW[0].timestamp() * 1000)
        end_ms = int(WINDOW[1].timestamp() * 1000)
        assert bounds["gte"] == start_ms - 60_000
        assert bounds["lte"] == end_ms + 120_000
        assert bounds["format"] == "epoch_millis"

    def test_falls_back_to_host_query_when_vm_query_is_empty(self):
        cfg = make_cfg()
        responses = [fake_response([]), fake_response([HIT])]
        with mock.patch.object(log_search.requests, "post",
                               side_effect=responses) as post:
            lines = log_search.migration_failure_context(
                cfg, "vm-1", ("src-h", "dst-h"), *WINDOW)
        assert len(lines) == 1
        assert post.call_count == 2
        fallback = post.call_args_list[1].kwargs["json"]["query"]["bool"]["must"]
        host_clause = fallback[2]["bool"]
        assert {"match": {"Hostname": "src-h"}} in host_clause["should"]
        assert {"match": {"Hostname": "dst-h"}} in host_clause["should"]
        assert {"prefix": {"programname.keyword": "nova"}} in fallback

    def test_no_hits_anywhere_returns_empty(self):
        cfg = make_cfg()
        with mock.patch.object(log_search.requests, "post",
                               return_value=fake_response([])) as post:
            assert log_search.migration_failure_context(
                cfg, "vm-1", ("h1", "h2"), *WINDOW) == []
        assert post.call_count == 3

    def test_third_pass_finds_controller_errors_that_name_neither_vm_nor_hosts(self):
        # Observed on the 2026.1 lab: nova-api ValidationError on a controller
        # during a live migration, naming neither the VM nor the compute hosts.
        cfg = make_cfg()
        responses = [fake_response([]), fake_response([]), fake_response([HIT])]
        with mock.patch.object(log_search.requests, "post",
                               side_effect=responses) as post:
            lines = log_search.migration_failure_context(
                cfg, "vm-1", ("devstack04", "devstack06"), *WINDOW)
        assert len(lines) == 1
        assert post.call_count == 3
        last = post.call_args_list[2].kwargs["json"]["query"]["bool"]["must"]
        assert {"prefix": {"programname.keyword": "nova"}} in last
        assert all("Hostname" not in str(clause) for clause in last)

    def test_long_payload_is_truncated(self):
        cfg = make_cfg()
        hit = {"_source": dict(HIT["_source"], Payload="x" * 1000)}
        with mock.patch.object(log_search.requests, "post",
                               return_value=fake_response([hit])):
            [line] = log_search.migration_failure_context(
                cfg, "vm-1", ("h1", "h2"), *WINDOW)
        payload = line.split(": ", 1)[1]
        assert len(payload) == log_search.MAX_PAYLOAD_CHARS + 1  # + ellipsis
        assert payload.endswith("…")


class TestFailOpen:
    def test_http_error_is_swallowed(self):
        cfg = make_cfg()
        with mock.patch.object(log_search.requests, "post",
                               side_effect=log_search.requests.ConnectionError("down")):
            assert log_search.migration_failure_context(
                cfg, "vm-1", ("h1", "h2"), *WINDOW) == []

    def test_bad_json_is_swallowed(self):
        cfg = make_cfg()
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.side_effect = ValueError("not json")
        with mock.patch.object(log_search.requests, "post", return_value=response):
            assert log_search.migration_failure_context(
                cfg, "vm-1", ("h1", "h2"), *WINDOW) == []


class TestConfigKeys:
    JOBS = dict(prometheus_node_job="node", prometheus_libvirt_job="libvirt")

    def test_defaults_leave_the_feature_disabled(self):
        cfg = config.LoadbalancerConfig(**self.JOBS)
        assert cfg.opensearch_url == ""
        assert cfg.opensearch_index_pattern == "openstack-kolla-*"
        assert cfg.opensearch_timeout == 5
        assert cfg.opensearch_verify_tls is True
        assert not log_search.is_configured(cfg)

    def test_invalid_timeout_is_rejected(self):
        with pytest.raises(errors.ConfigError):
            config.LoadbalancerConfig(opensearch_timeout=0, **self.JOBS)
        with pytest.raises(errors.ConfigError):
            config.LoadbalancerConfig(opensearch_timeout="5", **self.JOBS)
