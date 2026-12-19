# security-update

[English](README.md) | Tiếng Việt

Cài các bản vá **security** đang chờ trong khi compute host vẫn phục vụ, chỉ tốn một lượt drain và
reboot khi bản vá thực sự đòi hỏi. Đây là mô hình kured / AWS `RebootIfNeeded`: vá thì rẻ, dời
instance thì đắt.

`unattended-upgrades` là nguồn sự thật duy nhất cho phạm vi "security only". Profile không bao giờ
chạy `apt-get dist-upgrade` và không tự duyệt một danh sách gói nào.

## Ba kết cục có thể cho mỗi host

| Kết cục | Runner làm gì | Quyết định ở đâu |
| --- | --- | --- |
| Không có gì chờ vá | `SKIPPED`, không dời instance | `security-plan` exit 3 |
| Vá tại chỗ, không cần reboot | Cài khi host còn enabled, rồi `SKIPPED` | `security-inplace` exit 3 |
| Cần reboot | Disable → drain → `maintenance` → reboot → health → restore | `security-inplace` exit 0 |

Host cũng bị drain trước khi cài nếu kế hoạch đụng nhóm rủi ro (`docker`, `containerd`, `runc`,
`qemu`, `libvirt`, `openvswitch`, `ovn`, `ceph`, `librados`, `librbd`), kể cả khi không có cờ
reboot: khởi động lại mấy thứ đó dưới chân instance đang chạy không đáng. Với Kolla các daemon này
nằm trong container nên trường hợp này hiếm khi xảy ra với gói của host.

## Hook

| Stage | Hook | Vai trò |
| --- | --- | --- |
| `pre_drain` | `security-plan` | Kiểm tra host, chốt danh sách gói đã duyệt, `capture: package_plan` |
| `pre_drain` | `security-inplace` | Cài tại chỗ, rồi quyết định drain hay skip (`reconcile`) |
| `maintenance` | `security-upgrade` | Cài phần cố ý để dành cho host đã drain (`reconcile`) |
| `maintenance` | `kernel-target` | `capture: expected_kernel` |
| `post_boot` | `verify-expected-kernel` | Kernel đang chạy phải trùng kernel đã ghi |
| `post_boot` | `verify-security-done` | Không gói **đã duyệt** nào còn pending |

Bản vá security công bố *sau* khi kế hoạch được chốt không làm fail lượt chạy; nó chỉ được in ra và
để dành cho lượt sau.

## Điều kiện bắt buộc trên host

`security-plan` từ chối host (rc 1) trừ khi đủ cả:

1. Có `/usr/bin/unattended-upgrade`.
2. `Unattended-Upgrade::Allowed-Origins` (hoặc `Origins-Pattern`) không chứa pocket `-updates`,
   `-proposed`, `-backports`. Pocket release trần như `Ubuntu:noble` thì được.
3. `Remove-Unused-Dependencies` **và** `Remove-Unused-Kernel-Packages` phải ghi tường minh là
   `false`. Bỏ trống bị từ chối, vì `unattended-upgrades` mặc định cái kernel là `true`.
4. Metadata apt không cũ quá 24 h (`/var/lib/apt/periodic/update-success-stamp`).
5. `dpkg --audit` rỗng và không process nào giữ lock apt/dpkg.

Drop-in tương ứng, ví dụ `/etc/apt/apt.conf.d/51wbalancer-security-only`:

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

Viết bằng heredoc, đừng dùng `printf "...\n..."`: một `\n` literal trong file đó làm apt báo
`E: Syntax error`. Kiểm bằng `apt-config dump | grep Unattended`.

Dừng timer apt trong lúc rollout để host không tự vá giữa chừng:

```bash
systemctl stop --now apt-daily.timer apt-daily-upgrade.timer
```

Bật lại khi rollout xong. Canonical Livepatch chỉ hoãn reboot chứ không bỏ được reboot.

## Cách chạy

```bash
python tools/profile_check.py profile-workspace/security-update/profile.yaml   # offline, không cần host

rsync -a profile-workspace/security-update/ COMPUTE_ADMIN:/etc/wbalancer/profiles/security-update/

rolling-maint --profile /etc/wbalancer/profiles/security-update/profile.yaml \
  -a YOUR_AGGREGATE --host-address COMPUTE=IP --ssh-key /path/to/key \
  --prom-url http://PROMETHEUS:9090 --notify off --dry-run COMPUTE
```

Bỏ `--dry-run` và thêm `-y` cho lượt thực thi đã duyệt.

`--dry-run` có chạy hook `pre_drain` nhưng không lưu state nên không capture gì.
`security-inplace` dựa đúng vào điểm đó: không có `WLB_PACKAGE_PLAN` thì nó không cài gì, chỉ in ra
một lượt chạy thật sẽ làm gì rồi exit 0. Vậy dry-run không bao giờ vá, nhưng cũng không chứng minh
được bước cài — hãy kiểm định trên một host canary trước.

## Xử lý sự cố

| Thông báo | Nghĩa là gì | Cách sửa |
| --- | --- | --- |
| `apt metadata older than 24h` | Index cũ; gặp 404 giữa lúc upgrade còn tệ hơn | `apt-get update` trên host |
| `allowed origins include a non-security pocket` | Drop-in sẽ kéo cả `-updates` | Thu hẹp `Allowed-Origins` |
| `... must be set to false in apt.conf.d` | Gỡ gói không nằm trong kế hoạch này | Thêm đủ hai dòng `Remove-Unused-*` |
| `no pending security updates` (rc 3) | Host đã vá rồi | Không phải làm gì |
| `unattended-upgrades lists X but apt does not upgrade it` | Kế hoạch và apt lệch nhau | Xử lý trạng thái apt bằng tay |
| `nothing left to upgrade` ở `maintenance` | Bước cài tại chỗ đã xong kế hoạch | Bình thường, không phải lỗi |
| Không resume được | Profile, config hoặc timeout đã đổi so với checkpoint | Hoàn tất hoặc reconcile lượt cũ; đừng xóa checkpoint |

## Kiểm định

Một lượt canary thật trên compute host Kolla (Ubuntu 24.04, `unattended-upgrades` 2.9.1): 7 gói cài
tại chỗ trong 34 s khi 11 instance vẫn chạy, sau đó `reboot-required` được đặt nên runner drain
11/11 instance trong 1121 s với 0 lỗi, reboot 281 s, qua health 328 s rồi restore host. `post_boot`
báo `running=6.8.0-155-generic expected=6.8.0-155-generic` và `no security update pending`.
