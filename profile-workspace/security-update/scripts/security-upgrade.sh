#!/bin/sh
set -eu
# Install the security updates approved at pre_drain. Runs on a drained host.
: "${WLB_PACKAGE_PLAN:?approved package plan missing}"
approved=$(printf '%s\n' "$WLB_PACKAGE_PLAN" | awk '$1 == "Inst" {print $2}' | sort -u)
test -n "$approved" || { echo 'approved plan lists no package' >&2; exit 1; }

audit=$(dpkg --audit) || exit 1
test -z "$audit" || { printf '%s\n' "$audit" >&2; exit 1; }

# The timer may have installed part of the plan between pre_drain and here.
# Accepted: what is left is a subset of the approved package names.
plan=$(unattended-upgrade --dry-run -v) || { printf '%s\n' "$plan" >&2; exit 1; }
current=$(printf '%s\n' "$plan" | sed -n 's/^Packages that will be upgraded: *//p' | tr ' ' '\n' | sed '/^$/d' | sort -u)
if [ -z "$current" ]; then
    echo 'nothing left to upgrade (approved security updates already installed)'
    exit 0
fi
extra=$(printf '%s\n' "$current" | grep -vxF "$approved" || true)
if [ -n "$extra" ]; then
    echo "security plan gained packages that were not approved: $(echo $extra)" >&2
    exit 1
fi

DEBIAN_FRONTEND=noninteractive unattended-upgrade -v
