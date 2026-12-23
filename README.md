# lagfk-lab — Forward walking vs lagged Feynman–Kac estimators, exact finite-particle census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*A Lyapunov approach to lagged Feynman–Kac particle models*
(Del Moral, Gerber, Jasra; arXiv:2612.36287, nộp 22/12/2026).
**Chỉ đọc abstract** — lab này không tái lập ước lượng Lyapunov, lý thuyết
h-process hay số liệu harmonic oscillator của tác giả; mọi định nghĩa dưới
đây là của lab.

## Mô hình

Chuỗi Markov hữu hạn trạng thái, ma trận chuyển `P` và thế `G > 0` hữu tỉ.
Một cửa sổ độ dài `L`: `N` walker được resample theo trọng số `G(X_t)` rồi
mutate qua `P` tại mỗi bước `t = 0..L-1`. Hàm `f` đánh giá trên trạng thái
tổ tiên `X_m` tại thời điểm đánh dấu `m` (`k = L - m` là độ trễ tới cuối cửa sổ).

Mục tiêu: `theta = E[f(X_m) prod_{t<L} G(X_t)] / E[prod_{t<L} G(X_t)]`.

Ba estimator một cửa sổ, tính **exact bằng `Fraction`** qua DP trên cấu hình
hạt hoán đổi được (đếm theo loại `(hiện tại, tổ tiên)`), mang theo mô-men
chung của `Pprod = prod_t Zbar_t` (tích hằng số chuẩn hoá thực nghiệm):

- **Forward walking**: `FW = mean_i f(tổ tiên_i)` — estimator tỉ số.
- **Lagged, mẫu số oracle**: `Pprod * FW / gamma_1`.
- **Lagged, mẫu số độc lập**: `(Pprod * FW) / Pprod'` với `Pprod'` từ một hệ
  hạt độc lập cùng cấu hình.

Thêm: **time-averaged lagged** `sum(Pprod*FW)/sum(Pprod)` qua `n` cửa sổ độc
lập (chập exact, cỡ nhỏ), ESS kỳ vọng exact, và bản DP float cùng đệ quy cho
`N` lớn hơn (đối chiếu exact trong test, sai lệch tối đa ~1e-15 ở census kiểm).

Mô hình mặc định: 2 trạng thái, `mu` đều, `P` stay `3/5`, `G = (1, 4)`,
`f = (0, 1)`. Thư viện chuẩn thuần.

## Phát hiện chính (benchmark 8 bảng, ~27 giây)

- **Đồng nhất thức exact**: census 42 điểm `(N,L,m)`:
  `E[Pprod*FW] = gamma_f`, `E[Pprod] = gamma_1`, lagged-oracle **không bias
  tuyệt đối**, và `bias_FW = -Cov(Pprod, FW)/gamma_1` — bias của forward
  walking chính là hiệp phương sai giữa tích chuẩn hoá và trung bình tổ tiên.
- **Bias FW bão hòa theo `L`, không tăng theo cửa sổ**: `N=8, m=0`:
  bias `-0,0277 (L=1) → -0,0308 (L=2) → -0,0311 (L=3)` rồi phẳng tới `L=20`;
  `theta` hội tụ `0,8403` ngay từ `L=4`. Cửa sổ dài hơn không làm bias tệ hơn
  trong mô hình này — thông tin chọn lọc bão hòa theo tốc độ trộn.
- **Không bias nhưng thua MSE**: variance lagged-oracle tăng gần tuyến tính
  theo `L` (`0,098` tại `L=1` → `1,449` tại `L=20`, `N=8`) trong khi var FW
  bão hòa (`0,151`). Lưới 24 điểm `(g,L,N,m)`: tỉ lệ MSE lagged-oracle/FW
  nhỏ nhất `1,021`, **không điểm nào dưới 1**. Trường hợp cực đoan: `f` hằng
  thì FW hoàn hảo (bias = var = 0) còn lagged-oracle var `2,25` — nhiễu tích
  thuần túy. `G` hằng thì mọi estimator trùng nhau exact.
- **Mẫu số độc lập là thảm họa Jensen**: bias dương và khổng lồ
  (`+0,346` tại `N=8, L=6`, gấp 11 lần `|bias_FW|`; MSE `2,12` so `0,11`),
  tăng theo `L` (`+1,83`, MSE `99` tại `L=20`) và bùng nổ khi trộn yếu
  (stay `=1`: bias `+9,93`). Mô-men nghịch đảo `E[1/Pprod]` bị chi phối bởi
  các cửa sổ hiếm có `Pprod` nhỏ.
- **Thang `N`**: `N*bias_FW`: `-0,360 (N=2) → -0,224 (N=16)` tiến về hằng số
  (bias cấp `1/N`); `N*var_FW → ~1`; `N*bias_indep`: `11,09 → 2,27` cũng cấp
  `1/N` nhưng hằng số lớn hơn ~10 lần. MSE lagged-oracle/FW giữ ~`3,1` lần
  ở `L=6` mọi `N`.
- **Độ trễ `k` không dập bias FW**: tại `L=12, N=8`, bias FW gần phẳng
  `-0,0267` cho `k=2..9` (chỉ mép `k=0`: `-0,0050`, `k=12`: `-0,0311` khác);
  cái giảm theo `m` là variance FW (`0,139 → 0,031`) vì tổ tiên càng gần cuối
  càng ít suy thoái phả hệ. `theta` có cao nguyên nội bộ `0,8737` so hai mép
  `0,8403` / `0,5681`.
- **Thế mạnh không đơn điệu**: `|bias_FW|` đạt đỉnh quanh `g=3` (`0,0315`)
  rồi giảm (`g=20`: `0,0140`) vì `theta` bị ghim gần 1; ngược lại var
  lagged-oracle và bias mẫu-số-độc-lập tăng đơn điệu theo `g`. ESS kỳ vọng
  ổn định sau 1–2 bước (`N=8`: `6,19` tại `g=4`, `5,34` tại `g=10`).
- **Trộn yếu**: stay `1/2 → 9/10` làm `|bias_FW|` giảm sau đỉnh ở `3/5` nhưng
  bias mẫu-số-độc-lập tăng `0,284 → 0,834`. Khối lượng ban đầu hiếm
  (`mu1=1/10`) làm bias FW nặng nhất (`-0,084`).
- **Trung bình thời gian cứu lagged**: exact `N=2, L=3`: bias ratio-of-sums
  `-0,1796 (n=1) → -0,0294 (n=5)` với `n*bias` tiến về hằng số (cấp `1/n`),
  trong khi bias trung-bình-FW giữ nguyên `-0,1796` mọi `n` — chỉ variance
  giảm. Đây là cơ chế làm estimator lagged dùng được: chia hai tổng tích lũy,
  không chia từng cửa sổ.
- **Dấu bias do tương quan `f`–`G` quyết định**: đảo `f=(1,0)` lật dấu bias
  FW thành `+0,0311` đối xứng exact; bias mẫu-số-độc-lập vẫn dương.
  Mô hình 3 trạng thái (`G=(1/2,1,2)`, `f=(0,1,3)`) cùng bức tranh, biên độ
  lớn hơn (bias FW `-0,335`, var lagged-oracle `7,35` tại `N=4, L=6, m=0`).

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test, ~6 giây
python3 -m benchmarks.bench             # 8 bảng, ~27 giây
```

## English summary

Exact finite-particle census of forward-walking vs lagged (product-weighted)
Feynman–Kac estimators on a self-defined rational finite-state model
(abstract of arXiv:2612.36287 only; no reproduction of the authors' results).
The product-weighted estimator is exactly unbiased
(`E[Pprod*FW] = gamma_f`, `bias_FW = -Cov(Pprod,FW)/gamma_1`), yet its
variance grows linearly with window length and it never beats forward
walking in MSE on the census grid (min ratio 1.021). Forward-walking bias
saturates in window length and lag, scales as `1/N`, and flips sign with the
`f`–`G` correlation. Dividing by an independent copy of the normalising
product is catastrophic (Jensen inverse moments), while the time-averaged
ratio of sums has bias decaying as `1/n` exactly, unlike the mean of
forward-walking estimates whose bias is constant in `n`.

## Giấy phép

MIT — xem `LICENSE`.
