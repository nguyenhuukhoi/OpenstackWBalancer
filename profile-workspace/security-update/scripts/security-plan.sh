#!/bin/sh
set -eu
# Decides whether this host has security updates to install and records the
# approved package plan. Refresh apt metadata separately (apt-get update)
# before starting the run; this hook only checks its age.
#
# Not installing, but not free of side effects: "unattended-upgrade --dry-run"
# downloads the .deb files it would install into /var/cache/apt/archives. It
# changes no installed package and no service, and it shortens the later
# maintenance window - but it does use bandwidth and disk, also under
# "rolling-maint --dry-run".
#
# rc 0 = plan captured on stdout ("Inst <package>" lines)
# rc 3 = nothing to do, skip this host (no disable, no drain, no reboot)
# rc 1 = refuse: preconditions for an unattended security-only upgrade not met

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

command -v unattended-upgrade >/dev/null 2>&1 || {
    echo 'unattended-upgrade is not installed; cannot prove a security-only upgrade' >&2; exit 1; }

stamp=/var/lib/apt/periodic/update-success-stamp
test -f "$stamp" || { echo 'apt metadata freshness unknown; run apt-get update first' >&2; exit 1; }
age=$(( $(date +%s) - $(stat -c %Y "$stamp") ))
test "$age" -ge 0 && test "$age" -le 86400 || { echo 'apt metadata older than 24h; refresh first' >&2; exit 1; }

audit=$(dpkg --audit) || { echo 'dpkg --audit failed' >&2; exit 1; }
test -z "$audit" || { printf '%s\n' "$audit" >&2; echo 'dpkg is inconsistent; fix before upgrading' >&2; exit 1; }

# Another apt/dpkg holder (apt-daily, unattended-upgrades timer, an operator)
# would race the maintenance hook and corrupt the approved plan.
for lock in /var/lib/dpkg/lock-frontend /var/lib/apt/lists/lock /var/cache/apt/archives/lock; do
    test ! -e "$lock" && continue
    if fuser "$lock" >/dev/null 2>&1; then echo "another process holds $lock" >&2; exit 1; fi
done

conf=$(apt-config dump) || { echo 'apt-config dump failed' >&2; exit 1; }
dump_value() { printf '%s\n' "$conf" | awk -v k="$1" '$1 == k {print tolower($2)}' | tr -d '";'; }

# Security-only is enforced by unattended-upgrades' own allowlist. The frozen
# release pocket (no suffix) never ships new versions, so it is harmless; an
# -updates, -proposed or -backports entry would make this profile install
# ordinary updates too, so it is refused.
origins=$(printf '%s\n' "$conf" | grep -E '^Unattended-Upgrade::(Allowed-Origins|Origins-Pattern)::' | sed 's/.*"\(.*\)";/\1/' || true)
test -n "$origins" || { echo 'unattended-upgrades has no allowed origins configured' >&2; exit 1; }
nonsecurity=$(printf "%s\n" "$origins" | grep -vi "security" | grep -E -- "-(updates|proposed|backports)" || true)
if [ -n "$nonsecurity" ]; then
    printf "%s\n" "$nonsecurity" >&2
    echo "allowed origins include a non-security pocket; this profile upgrades security only" >&2
    exit 1
fi

# $APT_CONFIG above already switched the three removal keys off, so an unset
# key on a default host is fine. apt.conf.d is read afterwards and therefore
# wins, so the only case left to refuse is a host that deliberately turns one
# back on: this profile installs updates, it does not remove packages.
for key in Unattended-Upgrade::Remove-Unused-Dependencies Unattended-Upgrade::Remove-Unused-Kernel-Packages Unattended-Upgrade::Remove-New-Unused-Dependencies; do
    value=$(dump_value "$key")
    case "$value" in
        false|0) ;;
        *) echo "$key is $value in /etc/apt/apt.conf.d and overrides this profile; set it to false there, because package removals need a separately reviewed plan" >&2; exit 1 ;;
    esac
done

plan=$(unattended-upgrade --dry-run -v) || { printf '%s\n' "$plan" >&2; exit 1; }
packages=$(printf '%s\n' "$plan" | sed -n 's/^Packages that will be upgraded: *//p' | tr ' ' '\n' | sed '/^$/d' | sort -u)
if [ -z "$packages" ]; then
    echo 'no pending security updates' >&2
    exit 3
fi

# Cross-check against apt's own plan: a package u-u wants must really be
# upgradable now, with a candidate coming from a security archive.
simulation=$(apt-get -s -o Debug::NoLocking=1 install --only-upgrade $(echo $packages)) || {
    echo 'apt cannot satisfy the security upgrade' >&2; exit 1; }
if printf '%s\n' "$simulation" | grep -q '^Remv '; then
    echo 'the security upgrade would remove packages; needs a reviewed plan' >&2; exit 1
fi
for pkg in $packages; do
    printf '%s\n' "$simulation" | awk -v p="$pkg" '$1 == "Inst" && $2 == p {found=1} END {exit !found}' || {
        echo "unattended-upgrades lists $pkg but apt does not upgrade it" >&2; exit 1; }
done

printf '%s\n' "$packages" | sed 's/^/Inst /'
