#!/bin/sh
set -eu
# Recovery contract for the maintenance hook.
# rc 0  = the approved security updates are installed and dpkg is consistent
#         (security updates published since the plan was approved are out of
#         this run's scope and do not block it).
# rc 10 = provably safe to run the upgrade again: dpkg consistent and every
#         package still pending was in the approved plan.
# rc 1  = UNKNOWN, operator review: dpkg inconsistent, or part of the plan is
#         still pending while unapproved packages would be installed too.
audit=$(dpkg --audit) || exit 1
test -z "$audit" || exit 1
: "${WLB_PACKAGE_PLAN:?approved package plan missing}"
approved=$(printf '%s\n' "$WLB_PACKAGE_PLAN" | awk '$1 == "Inst" {print $2}' | sort -u)
test -n "$approved" || exit 1
plan=$(unattended-upgrade --dry-run -v) || exit 1
pending=$(printf '%s\n' "$plan" | sed -n 's/^Packages that will be upgraded: *//p' | tr ' ' '\n' | sed '/^$/d' | sort -u)
test -n "$pending" || exit 0
unfinished=$(printf '%s\n' "$pending" | grep -xF "$approved" || true)
test -n "$unfinished" || exit 0
extra=$(printf '%s\n' "$pending" | grep -vxF "$approved" || true)
test -z "$extra" || exit 1
exit 10
