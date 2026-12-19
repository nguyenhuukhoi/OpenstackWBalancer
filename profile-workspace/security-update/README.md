# security-update

[Tiếng Việt](README.vi.md)

Install the pending **security** updates while the compute host keeps serving, and spend a drain
plus a reboot only when the patch actually requires one. This is the kured / AWS
`RebootIfNeeded` model: patching is cheap, moving instances is not.

`unattended-upgrades` is the single source of truth for what "security only" means. The profile
never runs `apt-get dist-upgrade` and never approves a package list of its own.

## Three possible outcomes per host

| Outcome | What the runner does | Where it is decided |
| --- | --- | --- |
| Nothing pending, no reboot owed | `SKIPPED`, no instance moves | `security-plan` exits 3 |
| Nothing pending, but a reboot is owed | Drain and reboot, installing nothing | `security-plan` exits 0 with an empty plan |
| Patched in place, no reboot needed | Packages installed while the host is still enabled, then `SKIPPED` | `security-inplace` exits 3 |
| Reboot required | Disable → drain → `maintenance` → reboot → health → restore | `security-inplace` exits 0 |

A host is also drained before installing when the plan touches a risky group
(`docker`, `containerd`, `runc`, `qemu`, `libvirt`, `openvswitch`, `ovn`, `ceph`, `librados`,
`librbd`), even if no reboot flag is set: restarting those under running instances is not worth
the risk. On Kolla those daemons live inside containers, so this rarely fires for host packages.

## Hooks

| Stage | Hook | Role |
| --- | --- | --- |
| `pre_drain` | `security-plan` | Guard the host, freeze the approved package list, `capture: package_plan` |
| `pre_drain` | `security-inplace` | Install in place, then decide drain-or-skip (`reconcile`) |
| `maintenance` | `security-upgrade` | Install whatever was deliberately left for a drained host (`reconcile`) |
| `maintenance` | `kernel-target` | `capture: expected_kernel` |
| `post_boot` | `verify-expected-kernel` | The running kernel must equal the recorded one |
| `post_boot` | `verify-security-done` | No **approved** update may still be pending |

The reboot a host is owed matters as much as the packages it is owed. `unattended-upgrades` runs
from its own timer on a stock host, so by morning a compute node often has nothing left to install
and a `/var/run/reboot-required` that no one has honoured: the patch is installed but running
nowhere. `security-plan` therefore approves an empty plan for such a host instead of skipping it,
the install hooks do nothing, and the drain is spent on the reboot alone, exactly as kured would.

A security update published *after* the plan was frozen does not fail the run; it is printed and
left for the next pass.

`security-plan` does not take "security only" on trust. Beyond the host's origin allowlist, it asks
python-apt, package by package, which archives offer the version that will actually be installed:
it must be offered by an archive whose name ends in `-security`, every pocket offering it must be
signed, and it must really be newer than what is installed. A package no `-security` archive
carries is refused, with its archive names in the message.

That version is not apt's own candidate. `unattended-upgrades` calls `adjust_candidate()`, which
lowers the candidate to the highest version in an allowed origin whenever `-updates` has moved
ahead of `-security` -- the normal state for a few days after a fix lands. Judging apt's candidate
instead refused hosts whose only difference was that drift, so the check walks `pkg.versions`
(newest first) and takes the first version a `-security` archive offers, which is exactly the one
`unattended-upgrades` installs. When the two differ, the plan report names it:
`security-pocket version taken over a newer non-security one: systemd=1:255.4-1ubuntu8.19(apt:1:255.4-1ubuntu8.20)`.

## Host prerequisites

The profile runs on a stock Ubuntu host: no apt drop-in is required.

`unattended-upgrades` defaults `Remove-Unused-Kernel-Packages` and
`Remove-New-Unused-Dependencies` to **true**, so a default host would be free to remove packages
during the window. Rather than demand a drop-in on every host, each hook writes a temporary file
and exports `APT_CONFIG`, which apt reads in addition to `/etc/apt/apt.conf.d`, turning all three
removal keys off for that invocation only. Nothing under `/etc/apt` is touched, and plan, install
and verify therefore judge the same package set.

`/etc/apt/apt.conf.d` is read *after* `$APT_CONFIG` and wins, so `security-plan` still refuses
(rc 1) a host that deliberately sets one of the three to `true`; the message names the key. Apart
from that, it refuses the host unless all of these hold:

1. `/usr/bin/unattended-upgrade` exists.
2. `Unattended-Upgrade::Allowed-Origins` (or `Origins-Pattern`) contains no `-updates`,
   `-proposed` or `-backports` pocket. A bare release pocket such as `Ubuntu:noble` is fine.
3. The apt index can be refreshed. The hook runs `apt-get update` itself when
   `/var/lib/apt/periodic/update-success-stamp` is missing or over 24 h old, so a rollout needs no
   manual refresh per host; it then refuses the host if the stamp still did not move, or if apt
   reported a source it could not fetch.
4. `dpkg --audit` is empty and no process holds the apt/dpkg locks.

Ubuntu's own `/etc/apt/apt.conf.d/50unattended-upgrades` already satisfies point 2: it allows the
release pocket, `-security` and the two ESM security pockets, and leaves `-updates` commented out.
Check a host with:

```bash
apt-config dump | grep -E 'Allowed-Origins|Origins-Pattern|Remove-Unused'
```

If you do write a drop-in, use a heredoc, not `printf "...\n..."`: a literal `\n` in an apt
configuration file makes apt fail with `E: Syntax error`.

Stop the apt timers while a rollout is running, so the host does not patch itself mid-plan:

```bash
systemctl stop --now apt-daily.timer apt-daily-upgrade.timer
```

Re-enable them when the rollout is over. Canonical Livepatch only postpones a reboot, it does not
remove the need for one.

## Running it

```bash
python tools/profile_check.py profile-workspace/security-update/profile.yaml   # offline, no host

rsync -a profile-workspace/security-update/ COMPUTE_ADMIN:/etc/wbalancer/profiles/security-update/

rolling-maint --profile /etc/wbalancer/profiles/security-update/profile.yaml \
  -a YOUR_AGGREGATE --host-address COMPUTE=IP --ssh-key /path/to/key \
  --prom-url http://PROMETHEUS:9090 --notify off --dry-run COMPUTE
```

Drop `--dry-run` and add `-y` for the approved execution.

`--dry-run` runs the `pre_drain` hooks but stores no state, so nothing is captured.
`security-inplace` uses exactly that: with no `WLB_PACKAGE_PLAN` it installs nothing, prints what a
real run would do and exits 0. So a dry run never patches, but it also never proves the install
step — validate on one canary host first.

## Troubleshooting

| Message | Meaning | Fix |
| --- | --- | --- |
| `apt index is Ns old; refreshing` | Normal: the hook is refreshing the index itself | Nothing |
| `apt could not fetch every source` | apt exits 0 on a failed source, so a partly refreshed index is caught here | Fix or remove that source, then re-run |
| `15update-stamp is missing` | `apt-get update` worked but wrote no stamp, so freshness cannot be proven | Restore `/etc/apt/apt.conf.d/15update-stamp` (ships with `unattended-upgrades`) |
| `allowed origins include a non-security pocket` | The drop-in would pull `-updates` | Narrow `Allowed-Origins` |
| `... is true in /etc/apt/apt.conf.d and overrides this profile` | The host forces package removal back on | Set that key to `false`, or drop it and let the profile's own override apply |
| `no pending security updates` (rc 3) | Host already patched | Nothing to do |
| `unattended-upgrades lists X but apt does not upgrade it` | Plan and apt disagree | Resolve apt state by hand |
| `not offered by a trusted security archive: X[archives]` | No `-security` archive offers any version of X | Leave it to an ordinary update window; check pins and mirrors |
| `not offered by a trusted security archive: X[untrusted:V]` | The `-security` pocket offering V is unsigned | Fix the mirror's signing key |
| `not offered by a trusted security archive: X[V not newer than installed W]` | The plan lists X but its `-security` version is not an upgrade | Inspect `apt-cache policy X`; the plan and the index disagree |
| `nothing left to upgrade` in `maintenance` | In-place install already finished the plan | Expected, not an error |
| Run will not resume | Profile, config or timeouts changed since the checkpoint | Finish or reconcile the old run; do not delete checkpoints |

## Validation

One real canary on a Kolla compute host (Ubuntu 24.04, `unattended-upgrades` 2.9.1): 7 packages
installed in place in 34 s with 11 instances still running, then `reboot-required` was set, so the
runner drained 11/11 instances in 1121 s with 0 errors, rebooted in 281 s, passed health in 328 s
and restored the host. `post_boot` reported `running=6.8.0-155-generic
expected=6.8.0-155-generic` and `no security update pending`.

On a second host left at Ubuntu's default apt configuration (no drop-in, `apt-config dump | grep -c
Remove-Unused` = 0), `security-plan` returned rc 0 in 13 s and captured 7 packages. With
`Remove-Unused-Kernel-Packages "true"` placed in `/etc/apt/apt.conf.d`, the same hook returned
rc 1 and named that key.
