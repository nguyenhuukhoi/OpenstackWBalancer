"""Optional OpenSearch lookup that explains why a migration failed.

When ``OPENSEARCH_URL`` is configured, a failed migration step is followed by
one read-only search against the central-logging indices (Kolla's Fluentd
schema: ``@timestamp``, ``log_level``, ``programname``, ``Hostname``,
``Payload``) for ERROR/CRITICAL lines inside the failure window.  The result
is display-only: it is appended to the failure detail and logged, and it never
participates in any balancing or recovery decision.

Every failure here is swallowed (fail-open): a dead or slow OpenSearch must
never change the run's outcome.  With an empty URL the module does nothing.
"""

import logging

import requests

# How far the search window extends around the migration itself: scheduler and
# pre-check errors land shortly before the failure is observed, rollback and
# compute cleanup errors shortly after.
WINDOW_BEFORE_SECONDS = 60
WINDOW_AFTER_SECONDS = 120

MAX_LINES = 5
MAX_PAYLOAD_CHARS = 300

LOG_LEVELS = ["ERROR", "CRITICAL"]


def is_configured(cfg):
    return bool((getattr(cfg, "opensearch_url", "") or "").strip())


def migration_failure_context(cfg, vm_id, hosts, started_at, ended_at):
    """Return up to MAX_LINES formatted log lines explaining a failed step.

    ``hosts`` is the (src_host, dst_host) pair, ``started_at``/``ended_at``
    are the naive local datetimes already tracked around the migration.
    Returns [] when the lookup is disabled, finds nothing, or fails.
    """
    if not is_configured(cfg):
        return []
    try:
        window = _epoch_millis_window(started_at, ended_at)
        # Three passes, most to least specific: errors naming the VM, then
        # nova errors on the step's hosts, then nova errors anywhere in the
        # window (API/conductor/scheduler errors land on controllers and do
        # not always name the instance — observed on the 2026.1 lab).
        hits = _search(cfg, _vm_query(vm_id, window))
        if not hits:
            hits = _search(cfg, _host_query(hosts, window))
        if not hits:
            hits = _search(cfg, _nova_query(window))
        lines = [_format_hit(h) for h in hits[:MAX_LINES]]
        for line in lines:
            logging.warning("OpenSearch failure context: %s", line)
        if not lines:
            logging.info(
                "OpenSearch found no ERROR/CRITICAL lines for VM %s in the failure window",
                vm_id,
            )
        return lines
    except Exception as e:  # noqa: BLE001 - display-only lookup, never fails the run
        logging.warning("OpenSearch failure-context lookup failed (ignored): %s", e)
        return []


def _epoch_millis_window(started_at, ended_at):
    start = int(started_at.timestamp() * 1000) - WINDOW_BEFORE_SECONDS * 1000
    end = int(ended_at.timestamp() * 1000) + WINDOW_AFTER_SECONDS * 1000
    return start, end


def _base_filters(window):
    start, end = window
    return [
        {"range": {"@timestamp": {
            "gte": start, "lte": end, "format": "epoch_millis"}}},
        {"terms": {"log_level.keyword": LOG_LEVELS}},
    ]


def _vm_query(vm_id, window):
    # The VM UUID appears verbatim in Nova/Neutron payloads of every error
    # that names the instance; match_phrase keeps the dashes together.
    return {
        "size": MAX_LINES,
        "sort": [{"@timestamp": "asc"}],
        "_source": ["@timestamp", "Hostname", "programname", "log_level", "Payload"],
        "query": {"bool": {"must": _base_filters(window) + [
            {"match_phrase": {"Payload": vm_id}},
        ]}},
    }


def _host_query(hosts, window):
    # Fallback when no error names the VM: nova-* errors on either host of
    # the step.  Hostname is a text field, so a match on the service host name
    # ("devstack04") also hits the fully qualified form ("devstack04-dr-...").
    host_should = [{"match": {"Hostname": h}} for h in hosts if h]
    return {
        "size": MAX_LINES,
        "sort": [{"@timestamp": "asc"}],
        "_source": ["@timestamp", "Hostname", "programname", "log_level", "Payload"],
        "query": {"bool": {"must": _base_filters(window) + [
            {"bool": {"should": host_should, "minimum_should_match": 1}},
            {"prefix": {"programname.keyword": "nova"}},
        ]}},
    }


def _nova_query(window):
    # Last resort: nova errors anywhere in the cluster inside the window.
    return {
        "size": MAX_LINES,
        "sort": [{"@timestamp": "asc"}],
        "_source": ["@timestamp", "Hostname", "programname", "log_level", "Payload"],
        "query": {"bool": {"must": _base_filters(window) + [
            {"prefix": {"programname.keyword": "nova"}},
        ]}},
    }


def _search(cfg, body):
    url = (cfg.opensearch_url or "").strip().rstrip("/")
    pattern = (cfg.opensearch_index_pattern or "").strip() or "openstack-kolla-*"
    auth = None
    if (cfg.opensearch_user or "").strip():
        auth = (cfg.opensearch_user, cfg.opensearch_password or "")
    if not cfg.opensearch_verify_tls:
        # The operator opted out of verification (self-signed lab cert); the
        # per-request warning would otherwise flood every failure lookup.
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    response = requests.post(
        f"{url}/{pattern}/_search",
        json=body,
        auth=auth,
        timeout=cfg.opensearch_timeout,
        verify=cfg.opensearch_verify_tls,
    )
    response.raise_for_status()
    return response.json().get("hits", {}).get("hits", [])


def _format_hit(hit):
    source = hit.get("_source", {})
    timestamp = (source.get("@timestamp") or "")[:19]
    payload = " ".join((source.get("Payload") or "").split())
    if len(payload) > MAX_PAYLOAD_CHARS:
        payload = payload[:MAX_PAYLOAD_CHARS] + "…"
    return (f"{timestamp} {source.get('Hostname', '?')} "
            f"{source.get('programname', '?')} {source.get('log_level', '?')}: {payload}")
