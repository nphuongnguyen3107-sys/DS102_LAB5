import numpy as np
from src.base_clustering import BaseClustering


class KMeans(BaseClustering):
    """
    Thuật toán phân cụm K-Means.
    Thuật toán hoạt động theo phương pháp EM:
    1. Khởi tạo ngẫu nhiên K centroids
    2. E-step: Gán mỗi điểm dữ liệu vào cụm có centroid gần nhất
    3. M-step: Cập nhật centroid trung bình của các điểm trong cụm
    4. Lặp lại cho đến khi hội tụ
    """

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, tol: float = 1e-4, random_state: int | None = None):
        """
        Khởi tạo K-Means.
        Args:
            n_clusters: Số lượng cụm cần tìm (K)
            max_iter: Số vòng lặp tối đa
            tol: Ngưỡng dung sai để xác định hội tụ (khoảng cách di chuyển của centroids)
            random_state: Seed ngẫu nhiên để tái tạo kết quả
        """
        super().__init__(n_clusters, max_iter, tol, random_state)
        self._centroids: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> 'KMeans':
        """
        Huấn luyện mô hình K-Means bằng thuật toán EM.
        Args:
            X: Dữ liệu đầu vào, kích thước (n_samples, n_features)

        Returns:
            self: Đối tượng KMeans đã được huấn luyện

        Raises:
            ValueError: Nếu dữ liệu không hợp lệ
        """
        X = self._validate_data(X)
        n_samples, n_features = X.shape

        if n_samples < self.n_clusters:
            raise ValueError(
                f"Số lượng mẫu ({n_samples}) phải lớn hơn số cụm ({self.n_clusters})."
            )

        # 1. Khởi tạo centroids bằng cách chọn ngẫu nhiên từ các điểm dữ liệu
        indices = self._rng.choice(n_samples, size=self.n_clusters, replace=False)
        self._centroids = X[indices].copy()

        prev_centroids = None
        self._n_iterations = 0

        # Vòng lặp EM
        for iteration in range(self.max_iter):
            # E-step: Phân cụm (Expectation) - Gán điểm tới centroid gần nhất
            distances = self._compute_distances(X)
            self._labels = np.argmin(distances, axis=1)

            # M-step: Cập nhật centroids (Maximization) - Lấy trung bình các điểm
            new_centroids = self._recompute_centroids(X)

            # Kiểm tra sự hội tụ dựa trên khoảng cách di chuyển của các centroids
            shift = self._compute_centroid_shift(new_centroids, prev_centroids, iteration == 0)
            self._centroids = new_centroids
            self._n_iterations = iteration + 1
            if shift < self.tol:
                break

            prev_centroids = self._centroids.copy()

        # Tính toán Inertia (SSE) sau khi hội tụ để đánh giá chất lượng
        self._inertia = self._compute_inertia(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán nhãn cụm cho dữ liệu mới.
        Args:
            X: Dữ liệu đầu vào, kích thước (n_samples, n_features)

        Returns:
            np.ndarray: Mảng nhãn cụm, kích thước (n_samples,)

        Raises:
            RuntimeError: Nếu mô hình chưa được huấn luyện
            ValueError: Nếu dữ liệu không hợp lệ
        """
        self._check_is_fitted()
        X = self._validate_data(X)
        distances = self._compute_distances(X)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Huấn luyện mô hình và trả về nhãn cụm ngay lập tức.
        Args:
            X: Dữ liệu đầu vào, kích thước (n_samples, n_features)

        Returns:
            np.ndarray: Mảng nhãn cụm, kích thước (n_samples,)
        """
        return self.fit(X).labels_

    def _compute_distances(self, X: np.ndarray) -> np.ndarray:
        """
        Tính khoảng cách Euclidean bình phương giữa các điểm và centroids.
        Sử dụng công thức tối ưu: ||x - c||² = ||x||² - 2<x,c> + ||c||²
        Args:
            X: Dữ liệu đầu vào, kích thước (n_samples, n_features)
        Returns:
            np.ndarray: Ma trận khoảng cách, kích thước (n_samples, n_clusters)
        """
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)  # (n_samples, 1)
        centroids_sq = np.sum(self._centroids ** 2, axis=1)  # (n_clusters,)
        # <x,c>
        cross = X @ self._centroids.T  # (n_samples, n_clusters)
        distances = X_sq - 2 * cross + centroids_sq
        return distances

    def _recompute_centroids(self, X: np.ndarray) -> np.ndarray:
        """
        Cập nhật centroids bằng cách lấy trung bình của các điểm trong mỗi cụm.
        Xử lý trường hợp cụm rỗng bằng cách khởi tạo lại ngẫu nhiên một điểm từ dữ liệu.
        Args:
            X: Dữ liệu đầu vào

        Returns:
            np.ndarray: Centroids mới, kích thước (n_clusters, n_features)
        """
        new_centroids = np.zeros_like(self._centroids)
        n_samples = X.shape[0]

        for k in range(self.n_clusters):
            cluster_mask = self._labels == k
            cluster_points = X[cluster_mask]

            if len(cluster_points) > 0:
                new_centroids[k] = cluster_points.mean(axis=0)
            else:
                # Xử lý cụm rỗng: Chọn ngẫu nhiên một điểm từ toàn bộ dữ liệu làm tâm mới
                idx = self._rng.randint(n_samples)
                new_centroids[k] = X[idx]

        return new_centroids

    def _compute_centroid_shift(self, new_centroids: np.ndarray,
                                prev_centroids: np.ndarray | None,
                                is_first_iter: bool) -> float:
        """
        Tính khoảng cách di chuyển trung bình của các centroids.
        Returns:
            float: Giá trị dịch chuyển trung bình (0 nếu là vòng lặp đầu tiên)
        """
        if is_first_iter or prev_centroids is None:
            return float('inf')
        return np.mean(np.linalg.norm(new_centroids - prev_centroids, axis=1))

    def _compute_inertia(self, X: np.ndarray) -> float:
        """
        Tính Inertia (Sum of Squared Errors - SSE).
        Inertia = Σ ||x_i - centroid_{label_i}||²
        Args:
            X: Dữ liệu đầu vào
        Returns:
            float: Giá trị inertia (càng nhỏ cụm càng chặt chẽ)
        """
        total_inertia = 0.0
        for k in range(self.n_clusters):
            cluster_mask = self._labels == k
            if np.any(cluster_mask):
                cluster_points = X[cluster_mask]
                # Tổng bình phương khoảng cách từ các điểm trong cụm k đến tâm k
                distances = np.sum((cluster_points - self._centroids[k]) ** 2)
                total_inertia += distances
        return total_inertia

    @property
    def centroids_(self) -> np.ndarray:
        """
        Vị trí của các centroids sau khi huấn luyện.
        Returns:
            np.ndarray: Centroids, kích thước (n_clusters, n_features)
        """
        self._check_is_fitted()
        return self._centroids

    @property
    def inertia_(self) -> float:
        """
        Inertia (Tổng bình phương khoảng cách đến centroid gần nhất).
        Đây là chỉ số chính để đánh giá chất lượng phân cụm của K-Means.
        Returns:
            float: Giá trị inertia (SSE)
        """
        self._check_is_fitted()
        return self._inertia