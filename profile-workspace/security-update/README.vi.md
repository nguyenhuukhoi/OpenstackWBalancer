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
| Không có gì chờ vá, không nợ reboot | `SKIPPED`, không dời instance | `security-plan` exit 3 |
| Không có gì chờ vá nhưng đang nợ reboot | Drain và reboot, không cài gì | `security-plan` exit 0 với kế hoạch rỗng |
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

Món nợ reboot quan trọng ngang món nợ gói. Trên host nguyên bản, `unattended-upgrades` tự chạy theo
timer của nó, nên đến sáng compute thường không còn gì để cài nhưng lại còn `/var/run/reboot-required`
chưa ai xử lý: bản vá đã cài nhưng không chạy ở đâu cả. Vì vậy `security-plan` duyệt một kế hoạch rỗng
cho host đó thay vì bỏ qua nó; các hook cài đặt không làm gì, và lượt drain chỉ dành cho reboot — đúng
cách kured làm.

Bản vá security công bố *sau* khi kế hoạch được chốt không làm fail lượt chạy; nó chỉ được in ra và
để dành cho lượt sau.

`security-plan` không tin suông "chỉ security". Ngoài allowlist origin của host, nó hỏi python-apt
từng gói một xem **đúng bản sẽ thực sự được cài** đến từ archive nào: archive đó phải có tên kết thúc
bằng `-security`, mọi pocket cung cấp nó đều phải được ký, và bản đó phải thật sự cao hơn bản đang
cài. Gói mà không archive `-security` nào có sẽ bị từ chối, thông báo kèm tên archive.

Bản đó **không phải** bản ứng viên (candidate) của apt. `unattended-upgrades` gọi
`adjust_candidate()`, hàm này hạ candidate xuống bản cao nhất thuộc allowed origin mỗi khi
`-updates` đã đi trước `-security` -- trạng thái bình thường trong vài ngày sau khi một bản vá ra
mắt. Đọc candidate của apt sẽ từ chối nhầm những host mà khác biệt duy nhất là độ lệch đó, nên phép
kiểm duyệt `pkg.versions` (mới nhất trước) và lấy bản đầu tiên mà một archive `-security` cung cấp,
đúng bằng bản `unattended-upgrades` sẽ cài. Khi hai bản khác nhau, báo cáo kế hoạch nêu rõ:
`security-pocket version taken over a newer non-security one: systemd=1:255.4-1ubuntu8.19(apt:1:255.4-1ubuntu8.20)`.

## Điều kiện bắt buộc trên host

Profile chạy được trên host Ubuntu nguyên bản: **không cần drop-in apt nào**.

`unattended-upgrades` mặc định `Remove-Unused-Kernel-Packages` và `Remove-New-Unused-Dependencies` là
**true**, nên host default vẫn có thể gỡ gói trong cửa sổ bảo trì. Thay vì bắt mọi host khai báo
drop-in, mỗi hook tự ghi một file tạm và export `APT_CONFIG` — apt đọc file này **bổ sung** vào
`/etc/apt/apt.conf.d` — tắt cả ba khoá gỡ gói chỉ cho lần gọi đó. Không đụng gì dưới `/etc/apt`, và
plan – install – verify cùng nhìn một tập gói như nhau.

`/etc/apt/apt.conf.d` được đọc *sau* `$APT_CONFIG` nên nó thắng, vì vậy `security-plan` vẫn từ chối
(rc 1) host nào cố tình set một trong ba khoá thành `true`; thông báo sẽ nêu đích danh khoá đó.
Ngoài trường hợp đó, hook từ chối host trừ khi đủ cả:

1. Có `/usr/bin/unattended-upgrade`.
2. `Unattended-Upgrade::Allowed-Origins` (hoặc `Origins-Pattern`) không chứa pocket `-updates`,
   `-proposed`, `-backports`. Pocket release trần như `Ubuntu:noble` thì được.
3. Index apt làm mới được. Hook tự chạy `apt-get update` khi
   `/var/lib/apt/periodic/update-success-stamp` không có hoặc cũ quá 24 h, nên rollout không cần làm mới
   tay trên từng host; sau đó nó vẫn từ chối host nếu stamp không nhúch nhích, hoặc nếu apt báo có
   source không tải được.
4. `dpkg --audit` rỗng và không process nào giữ lock apt/dpkg.

File `/etc/apt/apt.conf.d/50unattended-upgrades` mặc định của Ubuntu đã thoả điểm 2 sẵn: nó cho phép
pocket release, `-security` và hai pocket ESM security, còn `-updates` thì để comment. Kiểm một host
bằng:

```bash
apt-config dump | grep -E 'Allowed-Origins|Origins-Pattern|Remove-Unused'
```

Nếu có viết drop-in thì dùng heredoc, đừng dùng `printf "...\n..."`: một `\n` literal trong file
cấu hình apt làm apt báo `E: Syntax error`.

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
| `apt index is Ns old; refreshing` | Bình thường: hook đang tự làm mới index | Không phải làm gì |
| `apt could not fetch every source` | apt trả rc=0 dù một source hỏng, nên index làm mới nửa vời bị bắt ở đây | Sửa hoặc bỏ source đó rồi chạy lại |
| `15update-stamp is missing` | `apt-get update` chạy được nhưng không ghi stamp nên không chứng minh được độ mới | Khôi phục `/etc/apt/apt.conf.d/15update-stamp` (đi kèm `unattended-upgrades`) |
| `allowed origins include a non-security pocket` | Drop-in sẽ kéo cả `-updates` | Thu hẹp `Allowed-Origins` |
| `... is true in /etc/apt/apt.conf.d and overrides this profile` | Host ép bật lại việc gỡ gói | Đặt khoá đó về `false`, hoặc bỏ hẳn để override của profile có hiệu lực |
| `no pending security updates` (rc 3) | Host đã vá rồi | Không phải làm gì |
| `unattended-upgrades lists X but apt does not upgrade it` | Kế hoạch và apt lệch nhau | Xử lý trạng thái apt bằng tay |
| `not offered by a trusted security archive: X[archives]` | Không archive `-security` nào có bản nào của X | Để lại cho cửa sổ update thường; kiểm pin và mirror |
| `not offered by a trusted security archive: X[untrusted:V]` | Pocket `-security` cung cấp V không được ký | Sửa khoá ký của mirror |
| `not offered by a trusted security archive: X[V not newer than installed W]` | Kế hoạch liệt kê X nhưng bản `-security` của nó không phải nâng cấp | Xem `apt-cache policy X`; kế hoạch và index đang bất nhất |
| `nothing left to upgrade` ở `maintenance` | Bước cài tại chỗ đã xong kế hoạch | Bình thường, không phải lỗi |
| Không resume được | Profile, config hoặc timeout đã đổi so với checkpoint | Hoàn tất hoặc reconcile lượt cũ; đừng xóa checkpoint |

## Kiểm định

Một lượt canary thật trên compute host Kolla (Ubuntu 24.04, `unattended-upgrades` 2.9.1): 7 gói cài
tại chỗ trong 34 s khi 11 instance vẫn chạy, sau đó `reboot-required` được đặt nên runner drain
11/11 instance trong 1121 s với 0 lỗi, reboot 281 s, qua health 328 s rồi restore host. `post_boot`
báo `running=6.8.0-155-generic expected=6.8.0-155-generic` và `no security update pending`.

Trên một host thứ hai để nguyên cấu hình apt mặc định của Ubuntu (không drop-in, `apt-config dump |
grep -c Remove-Unused` = 0), `security-plan` trả rc 0 trong 13 s và chốt 7 gói. Khi đặt
`Remove-Unused-Kernel-Packages "true"` vào `/etc/apt/apt.conf.d`, cũng hook đó trả rc 1 và nêu đích
danh khoá này.
