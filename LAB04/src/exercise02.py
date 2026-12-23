import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def fit_kmeans(X, k, random_state=42):
    """Trả đối tượng KMeans đã fit, n_init=10."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not 2 <= int(k) < len(X):
        raise ValueError('k phải >= 2 và nhỏ hơn số mẫu')
    return KMeans(n_clusters=int(k), random_state=random_state, n_init=10).fit(X)

def evaluate_clusters(X, labels):
    """Trả điểm silhouette trung bình."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n_labels = len(np.unique(labels))
    if X.ndim != 2 or len(X) != len(labels) or n_labels < 2 or n_labels >= len(X):
        raise ValueError('Silhouette cần 2 đến n-1 cụm và nhãn khớp dữ liệu')
    return float(silhouette_score(X, labels))

def summarize_clusters(data, labels):
    """DataFrame trung bình theo Cluster, loại Customer_ID."""
    if len(data) != len(labels):
        raise ValueError('Số nhãn phải bằng số dòng dữ liệu')
    numeric = data.drop(columns=['Customer_ID'], errors='ignore').select_dtypes(include='number')
    if numeric.empty:
        raise ValueError('Không có thuộc tính số để tổng hợp')
    return numeric.assign(Cluster=np.asarray(labels)).groupby('Cluster').mean()
