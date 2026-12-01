# CS116 — Sale Forecasting

Đồ án **Task 2: Sale Forecasting**, dự báo số lượng bán theo tháng cho từng cặp **cửa hàng (`location`) – sản phẩm (`item_id`)**, thuộc môn CS116, Trường Đại học Công nghệ Thông tin (UIT).

Repository lưu notebook phân tích khám phá dữ liệu (EDA), dữ liệu Parquet, tài liệu thuyết minh, slide báo cáo và bảng dự đoán đã xuất. Phương pháp trong báo cáo dùng **LightGBM riêng cho bốn nhóm nhu cầu**, đánh giá bằng **MAPE** trên tháng 12/2025 và dự báo tháng 01/2026.

## Thành viên

| Họ và tên | MSSV |
| --- | --- |
| Trần Quang Trường | 24521901 |
| Hà Xuân Thiện | 24520031 |
| Đinh Mạnh Hùng | 24520014 |

## Nội dung repository

| File | Nội dung | Dung lượng xấp xỉ |
| --- | --- | ---: |
| [visual_sales_forecasting_eda_rewrite.ipynb](visual_sales_forecasting_eda_rewrite.ipynb) | Notebook gồm 55 cell; xem trước dữ liệu, biểu đồ tổng quan và 21 phân tích hỗ trợ lựa chọn đặc trưng | 4,48 MiB |
| [content.docx](content.docx) | Thuyết minh gom nhóm dữ liệu, phân cụm, đặc trưng, mô hình, loss và EDA | 0,46 MiB |
| [report.pdf](report.pdf) | Slide báo cáo 19 trang, có bảng kết quả đánh giá | 0,58 MiB |
| `transaction_full_2025 (1).parquet` | 41.470.317 dòng giao dịch, 9 cột | 750,33 MiB |
| `event_full_2025 (1).parquet` | 30.322.216 dòng hành vi khách hàng, 8 cột | 152,22 MiB |
| `items (2).parquet` | 29.823 dòng danh mục sản phẩm, 11 cột | 2,77 MiB |
| `submission_sale_forecasting_4_features.pkl` | Bảng dự đoán Pandas, 30.996.756 dòng × 3 cột | 384,08 MiB |
| [requirements.txt](requirements.txt) | Thư viện để mở/chạy EDA và đọc dữ liệu | — |

Các file `.parquet` và `.pkl` được quản lý bằng **Git LFS**. Tổng dữ liệu và submission khoảng **1,26 GiB**; sau khi clone, cần tải các đối tượng LFS để đọc được chúng.

### Phạm vi tái lập

- Notebook hiện có tập trung vào **EDA**, sử dụng Polars và Matplotlib, có lưu kết quả và biểu đồ từ lần chạy trước.
- Quy trình huấn luyện và kết quả MAPE bên dưới được mô tả trong `content.docx` và `report.pdf`. Repository hiện **chưa có mã huấn luyện, trọng số LightGBM/XGBoost hoặc script sinh lại submission**.
- Hai đầu vào được notebook tham chiếu nhưng **chưa có trong repository**: `transaction_2024_2025.parquet` và `supervised.parquet`.
- Tên và vị trí dữ liệu hiện tại khác tên notebook mong đợi. Cần cấu hình theo hướng dẫn bên dưới trước khi chạy; chọn “Run All” ngay sau khi clone sẽ gặp lỗi thiếu file.

## Bài toán và dữ liệu

Biến mục tiêu là tổng số lượng bán của một sản phẩm tại một cửa hàng trong một tháng:

```text
sales_qty(location, item_id, month) = sum(quantity)
```

Các phân tích giao dịch trong notebook chủ yếu lọc `event_type == "Purchase"` và ngày `updated_date` hợp lệ. Không gian dự đoán được khảo sát là các cửa hàng quan sát được kết hợp với sản phẩm đang hoạt động (`sale_status == 1`).

### Các bảng đầu vào

**Giao dịch — `transaction_full_2025 (1).parquet`**

`customer_id`, `item_id`, `price`, `location`, `discount`, `bill_id`, `quantity`, `event_type`, `updated_date`.

Bảng này cung cấp lượng bán, cửa hàng, hóa đơn, khách hàng và thông tin giảm giá. Ngày giao dịch dùng trong EDA lấy từ `updated_date`.

**Hành vi — `event_full_2025 (1).parquet`**

`customer_id`, `item_id`, `price`, `quantity`, `event_type`, `event_date`, `created_date`, `updated_date`.

Các hành vi gồm xem sản phẩm (`view_item`) và thêm giỏ hàng (`add_to_cart`). Bảng không có `location`. Khi xây dựng đặc trưng theo thời gian, cần dùng `event_date` và cắt dữ liệu theo thời điểm dự báo; các mốc tạo/cập nhật có thể phản ánh thời điểm nhập dữ liệu.

**Danh mục — `items (2).parquet`**

`item_id`, `price`, `category_l1`, `category_l2`, `category_l3`, `category`, `brand`, `manufacturer`, `description`, `sale_status`, `size`.

`item_id` là chuỗi và có thể chứa số 0 ở đầu; cần giữ nguyên kiểu chuỗi khi xử lý hoặc xuất dữ liệu.

## Phương pháp trong báo cáo

### 1. Tổng hợp và chia nhóm nhu cầu

Gom giao dịch theo `location`, `item_id`, `month`. Với tháng mục tiêu `m`, chỉ dùng lịch sử **trước tháng `m`** để tính thống kê, đặc trưng và chia nhóm.

Các quy tắc được xét theo thứ tự sau; mỗi cặp thuộc nhóm đầu tiên thỏa điều kiện:

| Nhóm | Điều kiện | Ý nghĩa |
| --- | --- | --- |
| `cold_start` | `active_months <= 2` | Ít lịch sử bán |
| `intermittent` | `active_months <= 5` hoặc `months_since_last_sale_at_cutoff >= 3` hoặc `density <= 0.55` | Bán thưa hoặc đã lâu không bán |
| `low_volume` | `max_qty <= 3` hoặc (`median_qty <= 2` và `mean_qty <= 2.5`) | Lượng bán nhỏ |
| `regular` | Các trường hợp còn lại | Bán thường xuyên hoặc lượng bán lớn hơn |

Trong đó, `active_months` đếm tháng có `sales_qty > 0`; `density = active_months / history_months`. Các thống kê `max_qty`, `median_qty`, `mean_qty` được tính trên các tháng có bán thật trong lịch sử cho phép.

### 2. Đặc trưng

| Nhóm | Đặc trưng được mô tả |
| --- | --- |
| Lịch | `month_num`, `quarter_of_year`, `is_christmas_month`, `is_tet_month`, `is_big_sale_month`, `is_summer_month` |
| Chuỗi và khoảng cách | `n_rows_before`, `gap_from_prev_month` |
| Lượng bán trễ | `qty_lag_1`, `qty_lag_2`, `qty_lag_3`, `qty_roll_mean_3`, `qty_roll_max_3` |
| Danh mục mã hóa | `location_code`, `item_id_code`, `category_code`, `brand_code` |

EDA còn đề xuất đặc trưng về tuổi sản phẩm, độ gần của lần bán cuối, chuỗi tháng bán liên tiếp, mức giảm giá, khách quay lại, độ phủ cửa hàng và hành vi thêm giỏ hàng. Đây là các hướng phân tích/mở rộng; không có mã huấn luyện trong repository để xác nhận toàn bộ chúng đã được dùng trong mô hình cuối.

### 3. Mô hình và hậu xử lý

- Slide báo cáo xác định **LightGBM** là mô hình chính, huấn luyện riêng theo từng nhóm nhu cầu.
- Tài liệu thuyết minh có đề cập so sánh ứng viên **LightGBM/XGBoost**, chọn theo MAPE validation của từng nhóm.
- Với `intermittent`, `low_volume`, `regular`, tài liệu mô tả bổ sung các tháng không có giao dịch với `sales_qty = 0`.
- Với `cold_start`, tài liệu mô tả dùng LightGBM khi đủ dữ liệu và dự đoán dự phòng bằng `1` cho trường hợp quá mới hoặc thiếu đặc trưng.
- Tối ưu được mô tả bằng weighted L1: `objective = "regression_l1"`, trọng số `1 / max(y, 1)`; tài liệu cũng nêu phương án objective/metric MAPE.
- Dự đoán số thực được chuyển thành số nguyên dương; ngưỡng làm tròn được tinh chỉnh trên validation. Tài liệu hiện không cung cấp ngưỡng cuối cùng.

Với mục tiêu dương, MAPE tính theo phần trăm:

```text
MAPE (%) = 100 / N * sum(abs(y - prediction) / y), với y > 0
```

Các hàng có mục tiêu bằng 0 cần quy ước đánh giá riêng; tài liệu hiện chưa cung cấp đầy đủ mã tính metric để tái lập cách xử lý này.

### 4. Chia tập theo thời gian

- **Validation tháng 12/2025:** lịch sử dùng để chia nhóm và tạo đặc trưng chỉ đến tháng 11/2025.
- **Dự báo tháng 01/2026:** lịch sử chỉ đến tháng 12/2025.

Các phép mã hóa, xác định cửa hàng chính của khách hàng và thống kê tổng hợp cũng phải tuân theo cutoff khi áp dụng vào mô hình. Ví dụ, EDA về cửa hàng chính hiện tổng hợp toàn bộ lịch sử giao dịch đầu vào; cần tính lại theo cutoff trước khi sử dụng cho validation.

## Kết quả được công bố trong báo cáo

Các số dưới đây trích từ trang 17–18 của [report.pdf](report.pdf), **chưa được tính lại từ mã trong repository**. MAPE càng thấp càng tốt.

| Nhóm / tập đánh giá | MAPE (%) |
| --- | ---: |
| `cold_start` — validation 12/2025 | 23,68 |
| `intermittent` — validation 12/2025 | 27,50 |
| `low_volume` — validation 12/2025 | 34,96 |
| `regular` — validation 12/2025 | 54,39 |
| **Overall validation** | **37,20** |
| **Private test** | **37,55** |

## Nội dung EDA

Notebook bắt đầu bằng xem trước dữ liệu, phân bố thương hiệu, lượng bán ngày/tháng, đường EMA, các khách hàng/cửa hàng/sản phẩm/cặp bán nhiều và tỷ lệ lượng bán cục bộ so với toàn hệ thống.

Phần tiếp theo có 21 phân tích:

1. Phân bố mục tiêu tháng và tỷ trọng các lượng bán nhỏ.
2. Quan hệ giữa `lag_1` và khả năng bán tiếp tháng sau.
3. Các cặp cửa hàng–sản phẩm chưa từng bán trong không gian dự đoán.
4. Ánh xạ hành vi thêm giỏ hàng sang cửa hàng chính của khách hàng.
5. Sản phẩm chưa bán và sản phẩm bắt đầu bán muộn.
6. Mức độ gắn bó của khách hàng với cửa hàng.
7. Giảm giá lớn và sự thay đổi nhu cầu tháng kế tiếp.
8. Khoảng thời gian từ lần bán cuối và khả năng bán lại.
9. Ngày bán cuối trong tháng ngoài thông tin từ lag tháng.
10. Nhu cầu tập trung vào một khách hàng so với nhiều khách hàng.
11. Khách quay lại mua cùng sản phẩm tại cùng cửa hàng.
12. Khác biệt giữa thời điểm hành vi và thời điểm nhập dữ liệu; ngoại lệ quantity.
13. Thay đổi số cửa hàng đang bán một sản phẩm.
14. Độ dài chuỗi tháng bán liên tiếp.
15. Mức tập trung nhu cầu sản phẩm giữa các cửa hàng.
16. Kiểm tra ngoại lệ tỷ lệ giảm giá trong bảng `supervised.parquet`.
17. Đà tăng/giảm tổng lượng bán của cửa hàng.
18. Độ phủ ngày của dữ liệu hành vi; notebook ghi nhận tháng 12 chỉ đến 04/12/2025.
19. Xu hướng ba tháng và hiện tượng phục hồi sau giảm mạnh.
20. Nhu cầu phụ thuộc hoàn toàn vào khuyến mãi.
21. So sánh lịch sử 2024–2025 với các cặp chưa xuất hiện trong năm 2025.

Các phân tích là bằng chứng khám phá, chưa thay thế đánh giá mô hình theo thời gian. Khi kiểm tra khả năng bán ở tháng kế tiếp, cần loại các tháng không có dữ liệu mục tiêu tương lai để tránh coi thiếu dữ liệu là không bán.

## Cài đặt và sử dụng

### 1. Clone kèm dữ liệu lớn

Cài Git và Git LFS, sau đó chạy:

```powershell
git lfs install
git clone https://github.com/superhero12309/cs116-sales-forecasting.git
cd cs116-sales-forecasting
git lfs pull
```

Nếu chỉ cần đọc tài liệu/notebook trước, có thể clone với `GIT_LFS_SKIP_SMUDGE=1` rồi tải dữ liệu bằng `git lfs pull` sau. Trên GitHub, nếu notebook không hiển thị trực tiếp, tải về và mở bằng JupyterLab hoặc VS Code.

### 2. Tạo môi trường Python

Notebook gốc ghi nhận kernel **Python 3.13.5**. `requirements.txt` liệt kê các phụ thuộc trực tiếp phục vụ EDA và đọc artifact, chưa phải bản khóa môi trường huấn luyện gốc.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Polars được dùng để đọc lười và xử lý streaming các bảng lớn. Các phép group-by/join vẫn có thể cần nhiều RAM; nên chạy từng phần và theo dõi bộ nhớ.

### 3. Cấu hình notebook cho dữ liệu hiện có

Để giữ nguyên tên/vị trí các file đã cung cấp, thay **cell code đầu tiên** trong bản notebook làm việc bằng:

```python
from pathlib import Path
import gc
import polars as pl

DATA_DIR = Path(".")
PREVIEW_ROWS = 5
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(PREVIEW_ROWS + 2)
pl.Config.set_tbl_width_chars(240)
pl.Config.set_fmt_str_lengths(80)

def find_table(file_name: str) -> Path:
    matches = sorted(DATA_DIR.rglob(file_name))
    if not matches:
        raise FileNotFoundError(f"Missing {file_name} under {DATA_DIR.resolve()}")
    return matches[0]

TRANS_PATH = find_table("transaction_full_2025 (1).parquet")
EVENTS_PATH = find_table("event_full_2025 (1).parquet")
ITEMS_PATH = find_table("items (2).parquet")

for name, path in [
    ("events", EVENTS_PATH),
    ("items", ITEMS_PATH),
    ("transactions_2025", TRANS_PATH),
]:
    print(name, pl.read_parquet(path, n_rows=PREVIEW_ROWS, low_memory=True))
```

Mở notebook với working directory là thư mục repository. Sau khi chỉnh cell khởi tạo, có thể chạy các phần dùng ba bảng sẵn có. **Bỏ qua cell code trong Finding 16 và Finding 21** nếu chưa bổ sung hai file sau:

| File bổ sung | Phần cần file |
| --- | --- |
| `supervised.parquet` | Finding 16: audit các đặc trưng tỷ lệ trong bảng đã tạo |
| `transaction_2024_2025.parquet` | Finding 21: so sánh lịch sử 2024 và 2025 |

Nếu muốn dùng nguyên cell khởi tạo gốc, cần đặt dữ liệu vào `data/` với tên `transaction_full_2025.parquet`, `event_full_2025.parquet`, `items.parquet`, đồng thời bổ sung `transaction_2024_2025.parquet`. Notebook gốc cũng hỗ trợ tìm đệ quy trong `/kaggle/input` khi không có thư mục `data/`.

### 4. Đọc bảng dự đoán

File `.pkl` hiện có chứa **Pandas DataFrame**, không chứa mô hình đã huấn luyện:

| Cột | Kiểu dữ liệu | Ý nghĩa |
| --- | --- | --- |
| `location` | `int32` | Mã cửa hàng |
| `item_id` | `object` (chuỗi) | Mã sản phẩm |
| `quantity` | `int32` | Số lượng dự đoán |

Kiểm tra file hiện tại cho thấy **30.996.756 dòng**, không có giá trị thiếu ở ba cột; `quantity` nằm trong **[1, 100]**. Bảng không có cột tháng; tháng dự báo 01/2026 được xác định từ tài liệu thuyết minh.

```python
import pandas as pd

submission = pd.read_pickle("submission_sale_forecasting_4_features.pkl")
print(submission.shape)
print(submission.head())
print(submission.dtypes)
```

Chỉ đọc pickle từ nguồn tin cậy. Việc nạp toàn bộ bảng dự đoán cần bộ nhớ lớn hơn dung lượng file trên đĩa.

## Tài liệu tham khảo trong dự án

- [Thuyết minh đồ án — content.docx](content.docx).
- [Slide báo cáo và kết quả — report.pdf](report.pdf).
- [Notebook EDA](visual_sales_forecasting_eda_rewrite.ipynb).

Repository chưa kèm giấy phép sử dụng riêng cho mã nguồn hoặc dữ liệu.
