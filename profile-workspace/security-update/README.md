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
| Nothing pending | `SKIPPED`, no instance moves | `security-plan` exits 3 |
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

A security update published *after* the plan was frozen does not fail the run; it is printed and
left for the next pass.

## Host prerequisites

`security-plan` refuses the host (rc 1) unless all of these hold:

1. `/usr/bin/unattended-upgrade` exists.
2. `Unattended-Upgrade::Allowed-Origins` (or `Origins-Pattern`) contains no `-updates`,
   `-proposed` or `-backports` pocket. A bare release pocket such as `Ubuntu:noble` is fine.
3. `Remove-Unused-Dependencies` **and** `Remove-Unused-Kernel-Packages` are written explicitly as
   `false`. Unset is refused, because `unattended-upgrades` defaults the kernel one to `true`.
4. apt metadata is at most 24 h old (`/var/lib/apt/periodic/update-success-stamp`).
5. `dpkg --audit` is empty and no process holds the apt/dpkg locks.

A matching drop-in, for example `/etc/apt/apt.conf.d/51wbalancer-security-only`:

```
Unattended-Upgrade::Allowed-Origins {
    "${distro_id}:${distro_codename}";
    "${distro_id}ESMApps:${distro_codename}-apps-security";
    "${distro_id}ESM:${distro_codename}-infra-security";
    "${distro_id}:${distro_codename}-security";
};
Unattended-Upgrade::Remove-Unused-Dependencies "false";
Unattended-Upgrade::Remove-Unused-Kernel-Packages "false";
```

Write it with a heredoc, not `printf "...\n..."`: a literal `\n` in that file makes apt fail with
`E: Syntax error`. Check with `apt-config dump | grep Unattended`.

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
| `apt metadata older than 24h` | Stale index; a 404 mid-upgrade would be worse | `apt-get update` on the host |
| `allowed origins include a non-security pocket` | The drop-in would pull `-updates` | Narrow `Allowed-Origins` |
| `... must be set to false in apt.conf.d` | Removals are not covered by this plan | Add both `Remove-Unused-*` lines |
| `no pending security updates` (rc 3) | Host already patched | Nothing to do |
| `unattended-upgrades lists X but apt does not upgrade it` | Plan and apt disagree | Resolve apt state by hand |
| `nothing left to upgrade` in `maintenance` | In-place install already finished the plan | Expected, not an error |
| Run will not resume | Profile, config or timeouts changed since the checkpoint | Finish or reconcile the old run; do not delete checkpoints |

## Validation

One real canary on a Kolla compute host (Ubuntu 24.04, `unattended-upgrades` 2.9.1): 7 packages
installed in place in 34 s with 11 instances still running, then `reboot-required` was set, so the
runner drained 11/11 instances in 1121 s with 0 errors, rebooted in 281 s, passed health in 328 s
and restored the host. `post_boot` reported `running=6.8.0-155-generic
expected=6.8.0-155-generic` and `no security update pending`.
