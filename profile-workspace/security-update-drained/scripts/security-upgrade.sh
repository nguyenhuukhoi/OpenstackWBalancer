#!/bin/sh
set -eu
# Install the security updates approved at pre_drain. Runs on a drained host.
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
if [ -z "$approved" ]; then
    echo 'reboot-only plan: nothing to install on the drained host'
    exit 0
fi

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
