# FIT4112 – LAB03 Classification & LAB04 Clustering

Bộ bài thực hành đã hoàn thiện mã nguồn, notebook, dữ liệu, biểu đồ và bảng kết quả cho hai LAB của học phần FIT4112.

## Cấu trúc

- `LAB03/`: Classification – Decision Tree, Entropy, Gini, Information Gain, KNN, Gaussian Naive Bayes và đánh giá mô hình.
- `LAB04/`: Clustering – K-Means thủ công, K-Means scikit-learn, RFM, Elbow, Silhouette và so sánh Ward.

## Chạy kiểm thử

Yêu cầu Python 3.10+ và các thư viện trong `requirements.txt` của từng LAB.

```bash
cd LAB03
pip install -r requirements.txt
python -m pytest -q
```

```bash
cd LAB04
pip install -r requirements.txt
python -m pytest -q
```

## Notebook

Mở từng notebook trong `LAB03/notebooks/` và `LAB04/notebooks/` bằng Jupyter hoặc Google Colab. Các notebook đã được chạy và lưu output. Mã nguồn chuẩn nằm trong thư mục `src/`.

## Kết quả chính

- LAB03: 8/8 kiểm thử công khai đạt; KNN có F1 validation 0,7573 và F1 test 0,7423 trên dữ liệu Smart Retail giả lập.
- LAB04: 7/7 kiểm thử công khai đạt; K-Means RFM chọn K=2 theo Silhouette cao nhất 0,4811.

Dữ liệu trong các LAB là dữ liệu thực hành Smart Retail giả lập do bộ tài liệu cung cấp, không phải dữ liệu khách hàng thực. `submission.json` chưa đánh dấu đã nộp vì trạng thái GitHub chỉ được xác nhận sau khi repository được tạo và push thành công.
