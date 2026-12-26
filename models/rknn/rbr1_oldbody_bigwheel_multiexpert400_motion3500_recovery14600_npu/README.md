# Multi-expert phẳng nhanh, bản NPU (RKNN int16 dfp)

GRU lái 3500 + GRU đứng dậy 14600 + mạng chọn 400. Dùng cho robot **thân cũ, bánh to 100 mm**.

## Thử nhanh (không chạy motor)
```
cd /root/rv1106_c/models/rknn/rbr1_oldbody_bigwheel_multiexpert400_motion3500_recovery14600_npu
./npu_check .
```
Phải ra `PASS`: NPU trả lời giống bản fp32 trên cảm biến đã ghi sẵn.

## Có gì trong thư mục
| File | Việc |
|---|---|
| 5 file `.rknn`, `npu_policy.bin` | model, phải nằm chung một thư mục |
| `policy.json` | thứ tự 109 số đầu vào, thang đo action, bộ lọc, gain, tư thế đầu |
| `src/npu_multi.h`, `src/npu_multi.c` | thư viện để gọi model |
| `src/npu_check.c` | ví dụ ngắn nhất cách gọi |
| `npu_check`, `test_case.bin` | chương trình tự kiểm tra và dữ liệu của nó |

## Cách gọi
```c
#include "npu_multi.h"
float obs[109], action[6];
if (npu_multi_open(thu_muc_model)) dung();   // mở 1 lần
npu_multi_reset();                           // 1 lần, ngay trước khi vào vòng điều khiển
// mỗi 10 ms:
int m = npu_multi_step(obs, action);         // 0 = đang lái, 1 = đang đứng dậy, -1 = lỗi NPU: dừng motor
```
Build: chỉ biên dịch `npu_multi.c` (nó tự kéo các file `.c` còn lại vào):
```
arm-rockchip830-linux-uclibcgnueabihf-gcc -O2 -std=gnu11 -fno-math-errno -mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard \
  -Isrc -I<thư mục có rknn_api.h> chuong_trinh.c src/npu_multi.c -L/oem/usr/lib -lrknnmrt -lm
```

## Đầu vào: 109 số thô
Giống hệt model fp32 `knee109` đang chạy (`policy.json`, và `MODEL_FOLDER.md` mục 4.3).
- `obs[0..99]`: 4 khung, mỗi khung 25 số, **khung mới nhất trước**.
- `obs[100..107]`: action gối trái, phải (sau bộ lọc) của 4 khung đó. `obs[108] = 0`.
- **Không chuẩn hóa ở ngoài**, thư viện tự làm.
- **Không tự tăng dần lệnh vx, wz ở ngoài**, đưa thẳng lệnh tay cầm vào, thư viện tự làm.
- Odometry dùng bán kính bánh **0.0355**, như bản fp32.

## Đầu ra: 6 action trong khoảng -1..1
Thứ tự: bánh trái, bánh phải, hông trái, hông phải, gối trái, gối phải.
Sau đó làm như bản fp32: lọc `y += alpha * (action - y)`, rồi nhân `scale`, chân cộng thêm `default_pose`. Các số nằm trong `policy.json`.
Số đưa ngược vào `last_..._filtered` là `y`, tức là sau bộ lọc.

## Phải nhớ
1. Chạy đúng **100 Hz**. Không gọi `npu_multi_reset()` khi đang chạy: thư viện tự xóa bộ nhớ GRU lúc đổi model.
2. Một bước mất khoảng 1,2 ms, nhưng đã đo được một lần 15,8 ms do board bận. Vòng điều khiển nên chạy ưu tiên cao.
3. Gain: hông 10000/80, gối 20000/80, bánh 3/42.
4. Sau khi ngã và đứng dậy, robot đứng yên cho tới khi **thả cần lái một lần**.
5. Nếu tự đọc file `.rknn`: dùng đúng `scale` mà thư viện trả về, không dùng `fl` (luôn bằng 0).
6. Không gộp GRU thành 1 file `.rknn`: trên NPU thật, sigmoid chỉ lên 0,998 và `r * Wh` ra gần 0. Bản giả lập trên PC không báo lỗi này.
7. **Lỗi đã biết của mạng chọn** (bản fp32 cũng bị): trong sim, 1 trên 96 cặp robot ngã mà không được gọi đứng dậy. Nên có nút dừng.

## Đã kiểm tra
- NPU so với fp32, cùng cảm biến: lái lệch tối đa 0,003. Đứng dậy tối đa 0,023 khi nghiêng dưới 45 độ, 0,096 khi nằm ngửa.
- HIL với Isaac Sim, 96 cặp robot, 25 giây, có đẩy mạnh: còn đứng NPU 67, fp32 71. Chênh lệch này có thể là ngẫu nhiên.
- **Chưa chạy trên motor thật.**
