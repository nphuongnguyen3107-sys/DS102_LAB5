"""
Thuật toán Gaussian Mixture Model (GMM) triển khai thuần Numpy và thuật toán EM.
"""

import numpy as np
from src.base_clustering import BaseClustering


class GaussianMixture(BaseClustering):
    """
    Mô hình Hỗn hợp Gaussian (Gaussian Mixture Model - GMM).
    Mô hình biểu diễn dữ liệu dưới dạng tổng của K phân phối Gaussian
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: int | None = None,
        reg_covr: float = 1e-6
    ):
        """
        Khởi tạo Gaussian Mixture Model.
        """
        super().__init__(n_clusters, max_iter, tol, random_state)
        self.reg_covr = reg_covr

        self._weights = None      # pi_k
        self._means = None        # mu_k
        self._covars = None       # Sigma_k
        self._gamma = None        # Responsibilities
        self._log_likelihood = None

    def fit(self, X: np.ndarray) -> 'GaussianMixture':
        """
        Huấn luyện mô hình GMM bằng thuật toán EM thuần Numpy.
        """
        X = self._validate_data(X)
        n_samples, n_features = X.shape

        self._initialize_parameters(X, n_features)
        prev_log_likelihood = -np.inf

        for iteration in range(self.max_iter):
            # E-step: Tính xác suất hậu nghiệm
            self._e_step(X)

            # M-step: Cập nhật pi, mu, Sigma
            self._m_step(X)

            # Tính log-likelihood để kiểm tra hội tụ
            self._log_likelihood = self._compute_log_likelihood(X)

            self._n_iterations = iteration + 1
            if abs(self._log_likelihood - prev_log_likelihood) < self.tol:
                break

            prev_log_likelihood = self._log_likelihood

        # Chốt nhãn cuối cùng dựa trên xác suất cao nhất 
        # để đồng bộ với property labels_ của BaseClustering
        self._labels = np.argmax(self._gamma, axis=1)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn cụm cho dữ liệu mới."""
        self._check_is_fitted()
        X = self._validate_data(X)
        self._e_step(X)
        return np.argmax(self._gamma, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất hậu nghiệm cho mỗi thành phần."""
        self._check_is_fitted()
        X = self._validate_data(X)
        self._e_step(X)
        return self._gamma

    def score(self, X: np.ndarray) -> float:
        """Tính log-likelihood của dữ liệu."""
        self._check_is_fitted()
        X = self._validate_data(X)
        return self._compute_log_likelihood(X)

    def _logsumexp_numpy(self, a: np.ndarray, axis: int = 1) -> np.ndarray:
        """Thực thi log-sum-exp thuần Numpy để tránh underflow/overflow."""
        a_max = np.max(a, axis=axis, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
        out += a_max
        return out

    def _initialize_parameters(self, X: np.ndarray, n_features: int):
        """Khởi tạo tham số ban đầu ngẫu nhiên."""
        n_samples = X.shape[0]
        self._weights = np.ones(self.n_clusters) / self.n_clusters
        indices = self._rng.choice(n_samples, size=self.n_clusters, replace=False)
        self._means = X[indices].copy()
        self._covars = np.array([np.eye(n_features) for _ in range(self.n_clusters)])
        self._gamma = np.zeros((n_samples, self.n_clusters))

    def _e_step(self, X: np.ndarray):
        """E-step: Tính toán responsibilities gamma_k(x_n)."""
        n_samples = X.shape[0]
        log_weighted_likelihoods = np.zeros((n_samples, self.n_clusters))

        for k in range(self.n_clusters):
            log_weighted_likelihoods[:, k] = (
                np.log(self._weights[k] + 1e-300) + 
                self._log_gaussian(X, self._means[k], self._covars[k])
            )

        # Sử dụng hàm logsumexp tự viết bằng Numpy
        log_sum = self._logsumexp_numpy(log_weighted_likelihoods, axis=1)
        log_gamma = log_weighted_likelihoods - log_sum
        self._gamma = np.exp(log_gamma)

    def _m_step(self, X: np.ndarray):
        """M-step: Cập nhật pi, mu, Sigma dựa trên gamma."""
        n_samples, n_features = X.shape
        Nk = self._gamma.sum(axis=0)

        self._weights = Nk / n_samples
        self._means = (self._gamma.T @ X) / Nk[:, np.newaxis]

        for k in range(self.n_clusters):
            diff = X - self._means[k]
            weighted_diff = self._gamma[:, k:k+1] * diff
            self._covars[k] = (weighted_diff.T @ diff) / Nk[k]
            self._covars[k] += self.reg_covr * np.eye(n_features)

    def _log_gaussian(self, X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Tính log của hàm mật độ xác suất Gaussian đa biến."""
        n_features = X.shape[1]
        try:
            L = np.linalg.cholesky(cov)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            cov_reg = cov + 1e-6 * np.eye(n_features)
            L = np.linalg.cholesky(cov_reg)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            cov_inv = np.linalg.inv(cov_reg)

        diff = X - mean
        mahal_sq = np.sum(diff @ cov_inv * diff, axis=1)
        return -0.5 * (n_features * np.log(2 * np.pi) + log_det + mahal_sq)

    def _compute_log_likelihood(self, X: np.ndarray) -> float:
        """Tính tổng log-likelihood của dữ liệu."""
        n_samples = X.shape[0]
        log_weighted_likelihoods = np.zeros((n_samples, self.n_clusters))

        for k in range(self.n_clusters):
            log_weighted_likelihoods[:, k] = (
                np.log(self._weights[k] + 1e-300) + 
                self._log_gaussian(X, self._means[k], self._covars[k])
            )

        return np.sum(self._logsumexp_numpy(log_weighted_likelihoods, axis=1))

    @property
    def weights_(self) -> np.ndarray:
        self._check_is_fitted()
        return self._weights

    @property
    def means_(self) -> np.ndarray:
        self._check_is_fitted()
        return self._means

    @property
    def covars_(self) -> np.ndarray:
        self._check_is_fitted()
        return self._covars