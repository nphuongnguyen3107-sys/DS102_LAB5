"""
Các hàm tiện ích để tạo dữ liệu toy dataset cho các bài tập K-Means và GMM.
"""

import numpy as np


def generate_toy_dataset_1(random_state: int | None = None) -> np.ndarray:
    """
    Tạo dataset cho Assignment 1:
    - 200 điểm từ N((2, 2), I)
    - 200 điểm từ N((8, 3), I)
    - 200 điểm từ N((3, 6), I)
    
    với I là ma trận đơn vị 2x2.

    Args:
        random_state: Seed ngẫu nhiên

    Returns:
        X: Dữ liệu có kích thước (600, 2)
    """
    rng = np.random.RandomState(random_state)
    
    means = np.array([[2, 2], [8, 3], [3, 6]])
    cov = np.eye(2)  # Ma trận đơn vị
    
    n_points = 200
    data = []
    
    for mean in means:
        points = rng.multivariate_normal(mean, cov, n_points)
        data.append(points)
    
    X = np.vstack(data)
    return X


def generate_toy_dataset_2(random_state: int | None = None) -> np.ndarray:
    """
    Tạo dataset cho Assignment 2:
    - 1200 điểm từ N((2, 2), I)
    - 200 điểm từ N((8, 3), I)
    - 1000 điểm từ N((3, 6), I)
    
    Returns:
        X: Dữ liệu có kích thước (2400, 2)
    """
    rng = np.random.RandomState(random_state)
    
    means = np.array([[2, 2], [8, 3], [3, 6]])
    cov = np.eye(2)
    n_points_list = [1200, 200, 1000]
    
    data = []
    for mean, n_points in zip(means, n_points_list):
        points = rng.multivariate_normal(mean, cov, n_points)
        data.append(points)
    
    X = np.vstack(data)
    return X


def generate_toy_dataset_3(random_state: int | None = None) -> np.ndarray:
    """
    Tạo dataset cho Assignment 3:
    - 200 điểm từ N((2, 2), I) với I = [[1, 0], [0, 1]]
    - 200 điểm từ N((8, 3), I)
    - 200 điểm từ N((3, 6), Σ₂) với Σ₂ = [[10, 0], [0, 1]]
    
    Returns:
        X: Dữ liệu có kích thước (600, 2)
    """
    rng = np.random.RandomState(random_state)
    
    means = np.array([[2, 2], [8, 3], [3, 6]])
    covs = [
        np.eye(2),
        np.eye(2),
        np.array([[10, 0], [0, 1]])  # Covariance với variance lớn theo trục x
    ]
    n_points = 200
    
    data = []
    for mean, cov in zip(means, covs):
        points = rng.multivariate_normal(mean, cov, n_points)
        data.append(points)
    
    X = np.vstack(data)
    return X