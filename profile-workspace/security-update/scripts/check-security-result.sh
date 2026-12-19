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
# Force package removal off for this invocation, without touching the host's
# own configuration: apt reads $APT_CONFIG in addition to /etc/apt/apt.conf.d,
# and every hook of this profile sets it the same way, so plan, install and
# verify all judge the same package set. Stock Ubuntu leaves
# Remove-Unused-Kernel-Packages and Remove-New-Unused-Dependencies at their
# built-in default of true, so this is forced here rather than demanded of the
# host, and the profile runs on a default Ubuntu install with no drop-in.
uu_conf=$(mktemp) || { echo 'cannot create a temporary apt configuration' >&2; exit 1; }
trap 'rm -f "$uu_conf"' EXIT HUP INT TERM
cat > "$uu_conf" <<'UU_CONF'
Unattended-Upgrade::Remove-Unused-Dependencies "false";
Unattended-Upgrade::Remove-Unused-Kernel-Packages "false";
Unattended-Upgrade::Remove-New-Unused-Dependencies "false";
UU_CONF
APT_CONFIG=$uu_conf
export APT_CONFIG

audit=$(dpkg --audit) || exit 1
test -z "$audit" || exit 1
: "${WLB_PACKAGE_PLAN:?approved package plan missing}"
approved=$(printf '%s\n' "$WLB_PACKAGE_PLAN" | awk '$1 == "Inst" {print $2}' | sort -u)
# Reboot-only plan: there was nothing to install, so dpkg being consistent
# (checked above) is the whole of the contract.
test -n "$approved" || exit 0
plan=$(unattended-upgrade --dry-run -v) || exit 1
pending=$(printf '%s\n' "$plan" | sed -n 's/^Packages that will be upgraded: *//p' | tr ' ' '\n' | sed '/^$/d' | sort -u)
test -n "$pending" || exit 0
unfinished=$(printf '%s\n' "$pending" | grep -xF "$approved" || true)
test -n "$unfinished" || exit 0
extra=$(printf '%s\n' "$pending" | grep -vxF "$approved" || true)
test -z "$extra" || exit 1
exit 10
