import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier

def euclidean_distance(a, b):
    """Chuẩn L2 của hiệu hai vector."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError('Hai vector phải cùng kích thước')
    return float(np.linalg.norm(a - b))

def knn_predict(X, y, query, k):
    """Sắp xếp ổn định, bỏ phiếu nhị phân. Hòa chọn 0. K sai gây ValueError."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    query = np.asarray(query, dtype=float)
    if X.ndim != 2 or query.ndim != 1 or X.shape[1] != query.shape[0]:
        raise ValueError('Kích thước X/query không hợp lệ')
    if len(X) != len(y) or not 1 <= k <= len(X):
        raise ValueError('k phải nằm trong [1, số mẫu] và X/y phải cùng độ dài')
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError('Hàm này hỗ trợ nhãn nhị phân 0/1')
    distances = np.linalg.norm(X - query, axis=1)
    nearest = np.argsort(distances, kind='stable')[:k]
    positives = int(np.sum(y[nearest] == 1))
    negatives = int(np.sum(y[nearest] == 0))
    return int(positives > negatives)

def compute_metrics(y_true, y_pred):
    """Trả dict accuracy, precision, recall, f1. Lớp dương 1, chia 0 trả 0."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError('y_true và y_pred phải cùng kích thước')
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = len(y_true)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(accuracy=float(accuracy), precision=float(precision), recall=float(recall), f1=float(f1))

def build_classifiers():
    return dict(
        tree=DecisionTreeClassifier(max_depth=5, random_state=42),
        knn=make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
        nb=GaussianNB(),
        baseline=DummyClassifier(strategy='most_frequent')
    )
