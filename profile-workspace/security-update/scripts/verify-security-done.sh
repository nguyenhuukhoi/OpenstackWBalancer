#!/bin/sh
set -eu
# After the health gate, before compute is enabled again: every package of the
# approved plan must really be installed and dpkg must be consistent.
#
# Only the approved packages are judged. Security updates published while this
# host was being drained and rebooted are reported but do not fail the host:
# they were never part of this run's plan, and the next run will pick them up.
: "${WLB_PACKAGE_PLAN:?approved package plan missing}"
approved=$(printf '%s\n' "$WLB_PACKAGE_PLAN" | awk '$1 == "Inst" {print $2}' | sort -u)
test -n "$approved" || { echo 'approved plan lists no package' >&2; exit 1; }

audit=$(dpkg --audit) || { echo 'dpkg --audit failed' >&2; exit 1; }
test -z "$audit" || { printf '%s\n' "$audit" >&2; exit 1; }

plan=$(unattended-upgrade --dry-run -v) || { printf '%s\n' "$plan" >&2; exit 1; }
left=$(printf '%s\n' "$plan" | sed -n 's/^Packages that will be upgraded: *//p' | tr ' ' '\n' | sed '/^$/d' | sort -u)
if [ -z "$left" ]; then
    echo 'no security update pending'
    exit 0
fi
unfinished=$(printf '%s\n' "$left" | grep -xF "$approved" || true)
if [ -n "$unfinished" ]; then
    echo "approved security updates still pending after maintenance: $(echo $unfinished)" >&2
    exit 1
fi
echo "approved plan installed; newly published security updates pending for the next run: $(echo $left)"
