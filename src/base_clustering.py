from abc import ABC, abstractmethod
import numpy as np
from typing import Self, Optional

class BaseClustering(ABC):
    """
    Lớp cơ sở trừu tượng cho tất cả các thuật toán phân cụm.
    Cung cấp khung làm việc chung cho các mô hình như KMeans và GMM.
    """

    def __init__(
        self, 
        n_clusters: int, 
        max_iter: int = 100, 
        tol: float = 1e-4, 
        random_state: Optional[int] = None
    ):
        """
        Khởi tạo thuật toán phân cụm cơ sở.
        Args:
            n_clusters: Số lượng cụm cần tìm (K).
            max_iter: Số vòng lặp tối đa của thuật toán.
            tol: Ngưỡng dung sai để xác định sự hội tụ.
            random_state: Seed để tái tạo kết quả ngẫu nhiên một cách nhất quán.
        """
        if n_clusters <= 0:
            raise ValueError("n_clusters phải là số nguyên dương.")

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        # Khởi tạo RNG cục bộ để tránh ảnh hưởng global seed
        self._rng = np.random.RandomState(random_state)
        self._labels = None
        self._n_iterations = 0
        self._inertia = None

    def _validate_data(self, X: np.ndarray) -> np.ndarray:
        """
        Kiểm tra tính hợp lệ của dữ liệu đầu vào.
        Args:
            X: Dữ liệu cần kiểm tra.
        Returns:
            X: Dữ liệu sau khi đã đảm bảo là numpy array.
        """
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"Dữ liệu đầu vào phải là mảng 2 chiều (n_samples, n_features). Hiện tại là: {X.ndim}D")
        if np.any(np.isnan(X)) or np.any(np.isinf(X)):
            raise ValueError("Dữ liệu đầu vào chứa giá trị NaN hoặc Inf.")
        return X

    def _check_is_fitted(self) -> None:
        """Kiểm tra xem mô hình đã được huấn luyện hay chưa."""
        if self._labels is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Vui lòng gọi hàm fit() trước khi sử dụng.")

    @abstractmethod
    def fit(self, X: np.ndarray) -> Self:
        """
        Huấn luyện mô hình phân cụm trên dữ liệu X.
        Args:
            X: Dữ liệu đầu vào có kích thước (n_samples, n_features).
        Returns:
            Self: Trả về chính đối tượng mô hình hiện tại.
        """
        pass

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Huấn luyện mô hình và trả về nhãn dự đoán cho tập dữ liệu đó.
        Args:
            X: Dữ liệu đầu vào (n_samples, n_features).
        Returns:
            np.ndarray: Mảng nhãn dự đoán cho tập huấn luyện.
        """
        return self.fit(X).predict(X)

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán nhãn cụm cho dữ liệu mới.
        Args:
            X: Dữ liệu đầu vào có kích thước (n_samples, n_features).
        Returns:
            np.ndarray: Mảng nhãn dự đoán có kích thước (n_samples,).
        """
        pass

    @property
    def labels_(self) -> np.ndarray:
        """Nhãn cụm cho từng điểm dữ liệu trong tập huấn luyện."""
        self._check_is_fitted()
        return self._labels

    @property
    def n_iterations_(self) -> int:
        """Số vòng lặp thực tế thuật toán đã chạy cho đến khi hội tụ."""
        return self._n_iterations

    @property
    def inertia_(self) -> Optional[float]:
        """
        Tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm gần nhất (SSE).
        Trả về None nếu mô hình chưa được huấn luyện.
        """
        return self._inertia