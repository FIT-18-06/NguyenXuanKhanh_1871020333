import numpy as np

def assign_clusters(X, centroids):
    """Vector chỉ số tâm gần nhất, hòa chọn tâm đầu."""
    X = np.asarray(X, dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    if X.ndim != 2 or centroids.ndim != 2 or X.shape[1] != centroids.shape[1] or len(centroids) == 0:
        raise ValueError('X và centroids phải là ma trận tương thích, có ít nhất một tâm')
    distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    return np.argmin(distances, axis=1)

def update_centroids(X, labels, old_centroids):
    """Trung bình từng nhóm. Giữ tâm cũ khi rỗng."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    old = np.asarray(old_centroids, dtype=float)
    if X.ndim != 2 or old.ndim != 2 or X.shape[1] != old.shape[1] or len(X) != len(labels):
        raise ValueError('Kích thước dữ liệu không tương thích')
    updated = old.copy()
    for j in range(len(old)):
        members = X[labels == j]
        if len(members):
            updated[j] = members.mean(axis=0)
    return updated

def compute_wcss(X, labels, centroids):
    """Tổng bình phương khoảng cách tới tâm được gán."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    centroids = np.asarray(centroids, dtype=float)
    if len(X) != len(labels) or np.any(labels < 0) or np.any(labels >= len(centroids)):
        raise ValueError('Nhãn cụm không hợp lệ')
    residuals = X - centroids[labels]
    return float(np.sum(residuals ** 2))

def kmeans_manual(X, initial_centroids, max_iter=100):
    if max_iter < 1:
        raise ValueError
    X = np.asarray(X, dtype=float)
    c = np.asarray(initial_centroids, float).copy()
    for _ in range(max_iter):
        y = assign_clusters(X, c)
        new = update_centroids(X, y, c)
        if np.allclose(new, c):
            c = new
            break
        c = new
    return (assign_clusters(X, c), c)
