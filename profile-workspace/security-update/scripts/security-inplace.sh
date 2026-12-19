#!/bin/sh
set -eu
# Install the approved security updates WITHOUT draining, while the host is
# still enabled and running its guests, then decide whether a drain and reboot
# are needed at all. Same split as kured: the packages go on in place, the
# drain is spent only on the reboot.
#
# rc 0 = go on: disable, drain and reboot this host
#        (either because the patch now asks for a reboot, or because the plan
#         touches the container/virt stack and must be installed drained)
# rc 3 = done in place, no reboot needed: skip this host entirely
# rc 1 = refuse
#
# Safe here because on a Kolla host qemu, libvirt, openvswitch and ovn run in
# containers, not as host packages: upgrading host userland does not touch a
# running guest. The exception is the stack below, whose restart WOULD disturb
# guests or the data plane - that is handed to the drained maintenance stage.
# No captured plan means "rolling-maint --dry-run": it runs pre_drain hooks but
# keeps no state, so nothing was captured. Install nothing in that case, report
# what a real run would do, and let the runner print its own reboot decision.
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

if [ -z "${WLB_PACKAGE_PLAN:-}" ]; then
    echo "no captured package plan: dry-run, nothing installed"
    if [ -f /var/run/reboot-required ]; then
        echo "a real run would install in place, then drain and reboot (reboot-required is set)"
    else
        newest=$(find /boot -maxdepth 1 -name 'vmlinuz-*' -printf '%f\n' | sed 's/^vmlinuz-//' | sort -V | tail -1)
        if [ -n "$newest" ] && [ "$newest" != "$(uname -r)" ]; then
            echo "a real run would install in place, then drain and reboot (kernel $newest installed, running $(uname -r))"
        else
            echo "a real run would install in place and skip the drain, unless the patch sets reboot-required"
        fi
    fi
    exit 0
fi
approved=$(printf '%s\n' "$WLB_PACKAGE_PLAN" | awk '$1 == "Inst" {print $2}' | sort -u)
if [ -z "$approved" ]; then
    echo 'reboot-only plan: nothing to install, the drain is spent on the reboot alone'
    exit 0
fi

risky=$(printf '%s\n' "$approved" | grep -E '^(docker|containerd|runc|qemu|libvirt|openvswitch|ovn|ceph|librados|librbd|libvirt-daemon)' || true)
if [ -n "$risky" ]; then
    echo "plan touches the container/virt stack ($(echo $risky)); installing it on a drained host instead"
    exit 0
fi

audit=$(dpkg --audit) || exit 1
test -z "$audit" || { printf '%s\n' "$audit" >&2; exit 1; }

echo "installing in place on the still-enabled host: $(echo $approved)"
DEBIAN_FRONTEND=noninteractive unattended-upgrade -v

left=$(unattended-upgrade --dry-run -v | sed -n 's/^Packages that will be upgraded: *//p' | tr ' ' '\n' | sed '/^$/d' | sort -u)
unfinished=$(printf '%s\n' "$left" | grep -xF "$approved" || true)
if [ -n "$unfinished" ]; then
    echo "still pending after the in-place upgrade: $(echo $unfinished)" >&2
    exit 1
fi

if [ -f /var/run/reboot-required ]; then
    echo 'reboot-required is set: continuing to drain and reboot'
    exit 0
fi
newest=$(find /boot -maxdepth 1 -name 'vmlinuz-*' -printf '%f\n' | sed 's/^vmlinuz-//' | sort -V | tail -1)
test -n "$newest" || { echo 'no installed kernel found' >&2; exit 1; }
if [ "$newest" != "$(uname -r)" ]; then
    echo "newer kernel $newest installed (running $(uname -r)): continuing to drain and reboot"
    exit 0
fi

echo 'security updates installed in place; no reboot required, host keeps serving'
exit 3
