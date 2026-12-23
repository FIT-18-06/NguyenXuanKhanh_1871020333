import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier

def entropy(labels):
    """Trả về entropy theo bit. Tập rỗng trả 0."""
    if len(labels) == 0:
        return 0.0
    p = pd.Series(labels).value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())

def gini_impurity(labels):
    """Trả 0 cho tập rỗng, còn lại dùng tổng bình phương tỷ lệ."""
    if len(labels) == 0:
        return 0.0
    p = pd.Series(labels).value_counts(normalize=True)
    return float(1.0 - (p ** 2).sum())

def information_gain(data, feature, target):
    """Entropy cha trừ tổng entropy con có trọng số."""
    if len(data) == 0:
        return 0.0
    parent = entropy(data[target])
    weighted_child = sum(
        (len(group) / len(data)) * entropy(group[target])
        for _, group in data.groupby(feature, dropna=False)
    )
    return float(parent - weighted_child)

def train_decision_tree(X, y, max_depth):
    return DecisionTreeClassifier(
        max_depth=max_depth, criterion='entropy', random_state=42
    ).fit(X, y)
