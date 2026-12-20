# security-update-drained

[Tiếng Việt](README.vi.md)

Drain the host first, then install the pending **security** updates on an empty host and reboot
it. Nothing is patched underneath a running guest.

This is the conservative sibling of [`security-update`](../security-update/README.md). That
profile patches in place and spends a drain only when the patch demands a reboot; this one pays
the drain every time, in exchange for a host that is empty before a single package is unpacked.

`unattended-upgrades` is the single source of truth for what "security only" means. The profile
never runs `apt-get dist-upgrade` and never approves a package list of its own.

## Which of the two to use

| | `security-update` | `security-update-drained` |
| --- | --- | --- |
| Packages installed while guests run | yes | **never** |
| Instance moves when no reboot is needed | none | full drain |
| Reboot | only when required | **always** |
| Wall-clock per host | minutes | drain time + reboot |
| Good for | routine monthly patching | hosts running workloads that must not see a library swap |

The cost is not small: every host pays a full drain. On the lab a 45-VM host took 75 minutes to
drain. Choose this profile when the risk of restarting a library under a running guest outweighs
that time, not as the default.

## Two possible outcomes per host

| Outcome | What the runner does | Where it is decided |
| --- | --- | --- |
| Nothing pending, no reboot owed | `SKIPPED`, no instance moves | `security-plan` exits 3 |
| Anything pending, or a reboot owed | Disable → drain → install → reboot → health → restore | `security-plan` exits 0 |

A host owing only a reboot is handled too: `unattended-upgrades` runs from its own timer on a
stock host, so by morning a compute node often has nothing left to install and a
`/var/run/reboot-required` that no one has honoured -- the patch is installed but running nowhere.
`security-plan` approves an empty plan for such a host, `security-upgrade` installs nothing, and
the drain is spent on the reboot alone.

## Hooks

| Stage | Hook | Role |
| --- | --- | --- |
| `pre_drain` | `security-plan` | Guard the host, freeze the approved package list, `capture: package_plan` |
| `maintenance` | `security-upgrade` | Install the approved list on the drained host (`reconcile`) |
| `maintenance` | `kernel-target` | `capture: expected_kernel` |
| `post_boot` | `verify-expected-kernel` | The running kernel must equal the recorded one |
| `post_boot` | `verify-security-done` | No **approved** update may still be pending |

There is no `security-inplace` hook: that is the whole difference. The hooks are otherwise byte
identical to `security-update`, so a fix to one must be copied to the other -- the runner inlines
each script into the profile hash and refuses a path outside the profile directory, so they cannot
be shared.

Hours pass between `pre_drain` and `maintenance` while the host drains, and the host's own apt
timer may install part of the plan in that window. `security-upgrade` accepts that: what is left
must be a subset of the approved names. It refuses only if the plan **gained** a package.

## Why the reboot is unconditional

A drained host costs the same to reboot as to leave running, so there is no reason to skip it.
More importantly, a host that patches without rebooting keeps running the old code: on 2026-12-20
a `node_exporter` whose binary had been deleted 33 days earlier was still serving metrics from a
deleted inode, and only died when `unattended-upgrades` triggered a restart. An unconditional
reboot on an empty host turns that class of surprise into a controlled event.

## Host prerequisites

Identical to `security-update`: a stock Ubuntu host, no apt drop-in required. See
[that README](../security-update/README.md#host-prerequisites) for the full list and the
reasoning behind `APT_CONFIG`.

Stop the apt timers while a rollout is running, so the host does not patch itself mid-plan:

```bash
systemctl stop --now apt-daily.timer apt-daily-upgrade.timer
```

## Running it

```bash
python tools/profile_check.py profile-workspace/security-update-drained/profile.yaml   # offline

rsync -a profile-workspace/security-update-drained/ \
  COMPUTE_ADMIN:/etc/wbalancer/profiles/security-update-drained/

rolling-maint --profile /etc/wbalancer/profiles/security-update-drained/profile.yaml \
  -a YOUR_AGGREGATE --host-address COMPUTE=IP --ssh-key /path/to/key \
  --prom-url http://PROMETHEUS:9090 --notify off --dry-run COMPUTE
```

Drop `--dry-run` and add `-y` for the approved execution.

`--dry-run` runs `security-plan` but stores no state, so nothing is captured and nothing is
installed. It proves the plan and the drain arithmetic, never the install step -- validate on one
canary host first.

## Troubleshooting

Same messages as `security-update`; see
[its table](../security-update/README.md#troubleshooting). The two differences:

| Message | Meaning | Fix |
| --- | --- | --- |
| `security plan gained packages that were not approved: X` | A new advisory landed during the drain | Re-run; the next pass approves the larger plan |
| `reboot-only plan: nothing to install on the drained host` | Expected for a host that owed only a reboot | Nothing |
