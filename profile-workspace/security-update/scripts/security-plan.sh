#!/bin/sh
set -eu
# Decides whether this host has security updates to install and records the
# approved package plan. Refreshes the apt index itself when it is too old,
# so a rollout does not need a manual apt-get update on every host first.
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
trap 'rm -f "$uu_conf" "$uu_conf.pkgs"' EXIT HUP INT TERM
cat > "$uu_conf" <<'UU_CONF'
Unattended-Upgrade::Remove-Unused-Dependencies "false";
Unattended-Upgrade::Remove-Unused-Kernel-Packages "false";
Unattended-Upgrade::Remove-New-Unused-Dependencies "false";
UU_CONF
APT_CONFIG=$uu_conf
export APT_CONFIG

command -v unattended-upgrade >/dev/null 2>&1 || {
    echo 'unattended-upgrade is not installed; cannot prove a security-only upgrade' >&2; exit 1; }

audit=$(dpkg --audit) || { echo 'dpkg --audit failed' >&2; exit 1; }
test -z "$audit" || { printf '%s\n' "$audit" >&2; echo 'dpkg is inconsistent; fix before upgrading' >&2; exit 1; }

# Another apt/dpkg holder (apt-daily, unattended-upgrades timer, an operator)
# would race the maintenance hook and corrupt the approved plan.
for lock in /var/lib/dpkg/lock-frontend /var/lib/apt/lists/lock /var/cache/apt/archives/lock; do
    test ! -e "$lock" && continue
    if fuser "$lock" >/dev/null 2>&1; then echo "another process holds $lock" >&2; exit 1; fi
done

# A stale index is how an upgrade ends in a 404 halfway through: the versions
# it planned have already been superseded on the mirror. Refresh once here,
# after the lock check above has established that no apt-daily run is in
# flight, rather than leave an operator to do it on every host of the
# aggregate by hand. The age check stays as the arbiter: a refresh that does
# not actually move the stamp still refuses the host.
stamp=/var/lib/apt/periodic/update-success-stamp
stamp_age() {
    if [ -f "$stamp" ]; then echo $(( $(date +%s) - $(stat -c %Y "$stamp") )); else echo -1; fi
}
age=$(stamp_age)
if [ "$age" -lt 0 ] || [ "$age" -gt 86400 ]; then
    if [ "$age" -lt 0 ]; then
        echo 'apt index freshness unknown; refreshing' >&2
    else
        echo "apt index is ${age}s old; refreshing" >&2
    fi
    refresh_log=$(apt-get update 2>&1) || {
        printf '%s\n' "$refresh_log" | tail -5 >&2
        echo 'apt-get update failed; refusing to plan an upgrade on a stale index' >&2
        exit 1
    }
    # apt exits 0 even when a source could not be fetched: it only prints a
    # warning and keeps that source's old lists. For this profile that is not
    # good enough, because the half-refreshed source may be the security
    # archive, and the plan would then silently miss its updates.
    unfetched=$(printf '%s\n' "$refresh_log" | grep -E '^(E|W): .*(Failed to fetch|Could not resolve)' || true)
    if [ -n "$unfetched" ]; then
        printf '%s\n' "$unfetched" | tail -5 >&2
        echo 'apt could not fetch every source; the index is only partly refreshed' >&2
        exit 1
    fi
    age=$(stamp_age)
    if [ "$age" -lt 0 ]; then
        echo "apt-get update succeeded but $stamp was not written: /etc/apt/apt.conf.d/15update-stamp is missing, so index freshness cannot be proven" >&2
        exit 1
    fi
    if [ "$age" -gt 86400 ]; then
        echo "apt index still ${age}s old after a refresh; check the clock and the apt sources" >&2
        exit 1
    fi
    echo "apt index refreshed (${age}s old)" >&2
fi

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
# A host with nothing left to install can still be waiting for the reboot an
# earlier install asked for: the apt timer patches overnight on its own and
# sets /var/run/reboot-required, and skipping such a host would leave that
# patch installed but running nowhere. The same test as the profile's
# reboot_required_cmd, so plan and runner cannot disagree.
reboot_pending() {
    test -f /var/run/reboot-required && return 0
    booted=$(find /boot -maxdepth 1 -name 'vmlinuz-*' -printf '%f\n' | sed 's/^vmlinuz-//' | sort -V | tail -1)
    test -n "$booted" || return 1
    test "$booted" != "$(uname -r)"
}
if [ -z "$packages" ]; then
    if reboot_pending; then
        {
            echo 'no security update is pending, but a reboot is'
            echo 'plan: 0 to upgrade, 0 installed alongside, 0 to remove (reboot only)'
        } >&2
        # Non-empty on purpose: the runner refuses to capture an empty result,
        # and the later hooks read an empty package list as "reboot only".
        echo 'Reboot pending'
        exit 0
    fi
    echo 'no pending security updates' >&2
    exit 3
fi

# Cross-check against apt's own plan: a package u-u wants must really be
# upgradable now, with no removal attached.
simulation=$(apt-get -s -o Debug::NoLocking=1 install --only-upgrade $(echo $packages)) || {
    echo 'apt cannot satisfy the security upgrade' >&2; exit 1; }
remove_pkgs=$(printf '%s\n' "$simulation" | awk '$1 == "Remv" {print $2}' | sort -u)
if [ -n "$remove_pkgs" ]; then
    echo "the security upgrade would remove packages, which needs a reviewed plan: $(echo $remove_pkgs)" >&2
    exit 1
fi
for pkg in $packages; do
    printf '%s\n' "$simulation" | awk -v p="$pkg" '$1 == "Inst" && $2 == p {found=1} END {exit !found}' || {
        echo "unattended-upgrades lists $pkg but apt does not upgrade it" >&2; exit 1; }
done
# The allowlist checked above is host configuration: it says which origins
# unattended-upgrades MAY use, not where these particular versions come from.
# So prove it per package, from the same metadata apt installs by.
#
# Judge the version unattended-upgrades will install, which is not apt's own
# candidate: adjust_candidate() lowers the candidate to the highest version in
# an allowed origin whenever a newer one sits in -updates, a normal state for
# a few days after a CVE fix lands. pkg.versions is ordered newest first, so
# the first version offered by a -security archive is exactly the one that
# gets installed. Reading apt's candidate instead refused hosts whose only
# difference was that the two pockets had drifted apart.
#
# That version must also be signed everywhere it is offered, and it must
# really be newer than what is installed. A pin, a local mirror or a stale
# allowlist then cannot slip an ordinary update into the approved plan.
origin_check=$(printf '%s\n' "$packages" | python3 -c '
import sys
import apt

cache = apt.Cache()
bad = []
adjusted = []
for name in sys.stdin.read().split():
    pkg = cache[name]
    chosen = None
    for ver in pkg.versions:
        if any((origin.archive or "").endswith("-security") for origin in ver.origins):
            chosen = ver
            break
    if chosen is None:
        seen = {origin.archive for ver in pkg.versions for origin in ver.origins}
        seen.discard("now")
        bad.append(name + "[" + ",".join(sorted(a for a in seen if a)) + "]")
        continue
    if pkg.installed is not None and chosen <= pkg.installed:
        bad.append(name + "[" + chosen.version + " not newer than installed "
                   + pkg.installed.version + "]")
        continue
    # The installed version also carries a pseudo origin with archive "now"
    # and trusted False; it says nothing about the archive it came from, so
    # judge trust on the real pockets only.
    pockets = [origin for origin in chosen.origins
               if origin.archive and origin.archive != "now"]
    if not all(origin.trusted for origin in pockets):
        bad.append(name + "[untrusted:" + chosen.version + "]")
        continue
    if pkg.candidate is not None and chosen != pkg.candidate:
        adjusted.append(name + "=" + chosen.version + "(apt:" + pkg.candidate.version + ")")
print(" ".join(bad))
print(" ".join(adjusted))
') || { echo 'cannot verify package origins (python3-apt missing?)' >&2; exit 1; }
nonsecurity_pkgs=$(printf '%s\n' "$origin_check" | sed -n '1p')
adjusted_pkgs=$(printf '%s\n' "$origin_check" | sed -n '2p')
if [ -n "$nonsecurity_pkgs" ]; then
    echo "not offered by a trusted security archive: $nonsecurity_pkgs" >&2
    exit 1
fi

# Report the whole plan, not just the upgrades. stdout is the captured
# artifact and has to stay machine-readable, so this goes to stderr, where the
# runner's log keeps the hook's last 20 lines: one line per category survives
# even when a host has hundreds of packages pending.
printf '%s\n' "$packages" > "$uu_conf.pkgs"
alongside=$(printf '%s\n' "$simulation" | awk '$1 == "Inst" {print $2}' | sort -u \
    | grep -vxF -f "$uu_conf.pkgs" || true)
plan_count=$(printf '%s\n' "$packages" | wc -l | tr -d ' ')
alongside_count=0
test -z "$alongside" || alongside_count=$(printf '%s\n' "$alongside" | wc -l | tr -d ' ')
{
    echo "plan: $plan_count to upgrade, $alongside_count installed alongside, 0 to remove"
    echo "upgrade: $(echo $packages)"
    echo "alongside: ${alongside:-(none)}"
    echo "remove: (none; package removal is switched off for this run)"
    echo "security-pocket version taken over a newer non-security one: ${adjusted_pkgs:-(none)}"
} >&2

printf '%s\n' "$packages" | sed 's/^/Inst /'
