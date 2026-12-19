#!/bin/sh
set -eu
# After the health gate, before compute is enabled again: every package of the
# approved plan must really be installed and dpkg must be consistent.
#
# Only the approved packages are judged. Security updates published while this
# host was being drained and rebooted are reported but do not fail the host:
# they were never part of this run's plan, and the next run will pick them up.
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

: "${WLB_PACKAGE_PLAN:?approved package plan missing}"
approved=$(printf '%s\n' "$WLB_PACKAGE_PLAN" | awk '$1 == "Inst" {print $2}' | sort -u)

audit=$(dpkg --audit) || { echo 'dpkg --audit failed' >&2; exit 1; }
test -z "$audit" || { printf '%s\n' "$audit" >&2; exit 1; }

# Reboot-only plan: no package was due here. The reboot itself is judged by
# the kernel check that runs beside this hook, so a consistent dpkg is all
# this one has to establish.
if [ -z "$approved" ]; then
    echo 'reboot-only plan: no package was due; the kernel check verifies the reboot'
    exit 0
fi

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
