# Profile workspace

Template for writing your own `rolling-maint` maintenance profile. Copy `template/` and follow
[docs/profiles.md](../docs/profiles.md) ([Tiếng Việt](../docs/profiles.vi.md)).

```bash
cp -R profile-workspace/template profile-workspace/my-maintenance
python tools/profile_check.py profile-workspace/my-maintenance/profile.yaml   # offline schema check
```
Two finished profiles to read or reuse, a pair that differs only in when the host is emptied:
[security-update](security-update/README.md) ([Tiếng Việt](security-update/README.vi.md)) patches
security updates in place and drains only when the patch requires a reboot;
[security-update-drained](security-update-drained/README.md)
([Tiếng Việt](security-update-drained/README.vi.md)) drains the host first and always reboots, so
no package is installed underneath a running guest.
