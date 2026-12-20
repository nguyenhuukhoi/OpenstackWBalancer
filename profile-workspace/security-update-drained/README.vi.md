# security-update-drained

[English](README.md)

Drain sạch host trước, rồi mới cài các bản vá **security** đang chờ trên một host trống và reboot
nó. Không gói nào được cài bên dưới một máy ảo đang chạy.

Đây là bản dè dặt hơn của [`security-update`](../security-update/README.vi.md). Profile kia vá tại
chỗ và chỉ tốn một lần drain khi bản vá đòi reboot; profile này trả giá drain mọi lần, đổi lại
host luôn trống trước khi gói đầu tiên được bung ra.

`unattended-upgrades` là nguồn chân lý duy nhất cho khái niệm "chỉ security". Profile không bao
giờ chạy `apt-get dist-upgrade` và không bao giờ tự duyệt một danh sách gói của riêng nó.

## Chọn cái nào

| | `security-update` | `security-update-drained` |
| --- | --- | --- |
| Cài gói khi VM đang chạy | có | **không bao giờ** |
| Di chuyển VM khi không cần reboot | không | drain toàn bộ |
| Reboot | chỉ khi cần | **luôn luôn** |
| Thời gian mỗi host | vài phút | thời gian drain + reboot |
| Hợp với | vá định kỳ hàng tháng | host chạy tải không được phép thấy thư viện bị đổi |

Cái giá không nhỏ: mọi host đều phải drain đầy đủ. Trên lab, một host 45 VM mất 75 phút để drain.
Chọn profile này khi rủi ro restart một thư viện dưới chân VM đang chạy lớn hơn khoảng thời gian
đó, chứ không phải chọn làm mặc định.

## Hai kết cục cho mỗi host

| Kết cục | Runner làm gì | Quyết định ở đâu |
| --- | --- | --- |
| Không gói nào chờ, không nợ reboot | `SKIPPED`, không di chuyển VM nào | `security-plan` thoát 3 |
| Có gói chờ, hoặc đang nợ reboot | Disable → drain → cài → reboot → health → restore | `security-plan` thoát 0 |

Host chỉ nợ mỗi cái reboot cũng được xử lý: trên host nguyên bản, `unattended-upgrades` chạy theo
timer riêng của nó, nên đến sáng một compute node thường không còn gì để cài nhưng lại có
`/var/run/reboot-required` chưa ai thực hiện — bản vá đã cài nhưng không chạy ở đâu cả.
`security-plan` duyệt một kế hoạch rỗng cho host như vậy, `security-upgrade` không cài gì, và lần
drain được dùng trọn cho việc reboot.

## Các hook

| Stage | Hook | Vai trò |
| --- | --- | --- |
| `pre_drain` | `security-plan` | Canh host, chốt danh sách gói đã duyệt, `capture: package_plan` |
| `maintenance` | `security-upgrade` | Cài danh sách đã duyệt trên host đã drain (`reconcile`) |
| `maintenance` | `kernel-target` | `capture: expected_kernel` |
| `post_boot` | `verify-expected-kernel` | Kernel đang chạy phải đúng bằng kernel đã ghi |
| `post_boot` | `verify-security-done` | Không bản vá **đã duyệt** nào còn chờ |

Không có hook `security-inplace` — đó chính là toàn bộ khác biệt. Các hook còn lại giống hệt
`security-update` tới từng byte, nên sửa bên này phải chép sang bên kia: runner nhúng nội dung mỗi
script vào hash của profile và từ chối đường dẫn nằm ngoài thư mục profile, nên không chia sẻ
chung được.

Giữa `pre_drain` và `maintenance` có hàng giờ trôi qua trong lúc host drain, và apt timer của
chính host có thể cài mất một phần kế hoạch trong khoảng đó. `security-upgrade` chấp nhận điều ấy:
phần còn lại phải là tập con của danh sách đã duyệt. Nó chỉ từ chối khi kế hoạch **phình thêm** gói
mới.

## Vì sao reboot vô điều kiện

Một host đã drain thì reboot hay không cũng tốn như nhau, nên không có lý do gì để bỏ qua.

Quan trọng hơn: host vá xong mà không reboot thì vẫn đang chạy mã cũ. Ngày 20/12/2026, một tiến
trình `node_exporter` có binary đã bị xóa từ 33 ngày trước vẫn đang phục vụ metric bằng inode đã
xóa, và chỉ chết khi `unattended-upgrades` kích hoạt một lần restart. Reboot vô điều kiện trên host
trống biến loại bất ngờ đó thành một sự kiện có kiểm soát.

## Điều kiện bắt buộc trên host

Giống hệt `security-update`: host Ubuntu nguyên bản, không cần drop-in apt. Xem
[README đó](../security-update/README.vi.md#điều-kiện-bắt-buộc-trên-host) để biết danh sách đầy đủ
và lý do dùng `APT_CONFIG`.

Dừng apt timer trong lúc triển khai để host không tự vá giữa chừng:

```bash
systemctl stop --now apt-daily.timer apt-daily-upgrade.timer
```

## Cách chạy

```bash
python tools/profile_check.py profile-workspace/security-update-drained/profile.yaml   # offline

rsync -a profile-workspace/security-update-drained/ \
  COMPUTE_ADMIN:/etc/wbalancer/profiles/security-update-drained/

rolling-maint --profile /etc/wbalancer/profiles/security-update-drained/profile.yaml \
  -a YOUR_AGGREGATE --host-address COMPUTE=IP --ssh-key /path/to/key \
  --prom-url http://PROMETHEUS:9090 --notify off --dry-run COMPUTE
```

Bỏ `--dry-run` và thêm `-y` để chạy thật.

`--dry-run` có chạy `security-plan` nhưng không lưu state, nên không capture gì và không cài gì.
Nó chứng minh được kế hoạch và phép tính drain, **không** chứng minh được bước cài — hãy kiểm định
trên một host canary trước.

## Xử lý sự cố

Các thông báo giống `security-update`, xem
[bảng của nó](../security-update/README.vi.md#xử-lý-sự-cố). Hai điểm khác:

| Thông báo | Nghĩa là | Cách xử lý |
| --- | --- | --- |
| `security plan gained packages that were not approved: X` | Một advisory mới ra trong lúc đang drain | Chạy lại; lượt sau duyệt kế hoạch lớn hơn |
| `reboot-only plan: nothing to install on the drained host` | Bình thường, với host chỉ nợ reboot | Không cần làm gì |
