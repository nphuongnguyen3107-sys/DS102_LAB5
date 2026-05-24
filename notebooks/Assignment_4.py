"""
Bài tập 4: Triển khai Gaussian Mixture Model (GMM) bằng Numpy.

Mục tiêu: 
1. Huấn luyện GMM với thuật toán EM.
2. So sánh khả năng phân cụm của GMM với K-Means trên tập dữ liệu 
   có hình dạng phức tạp (covariance khác nhau).
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Xử lý đường dẫn để import từ src
root_dir = Path(__file__).resolve().parent
if root_dir.name == 'notebooks':
    root_dir = root_dir.parent

sys.path.insert(0, str(root_dir))
from src.kmeans import KMeans
from src.gmm import GaussianMixture

def generate_complex_dataset(random_state: int | None = None) -> np.ndarray:
    """Tạo dataset kết hợp từ Bài 3 để test GMM (có cụm hình oval)."""
    rng = np.random.RandomState(random_state)
    means = np.array([[2.0, 2.0], [8.0, 3.0], [3.0, 6.0]])
    covs = [np.eye(2), np.eye(2), np.array([[10.0, 0.0], [0.0, 1.0]])]
    
    data = [rng.multivariate_normal(m, c, 200) for m, c in zip(means, covs)]
    return np.vstack(data)

def plot_comparison(X, labels_km, labels_gmm, centroids_km, means_gmm, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Vẽ K-Means
    colors = plt.cm.Set2(np.linspace(0, 1, 3))
    for i in range(3):
        mask = labels_km == i
        ax1.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], alpha=0.5, s=20)
    ax1.scatter(centroids_km[:, 0], centroids_km[:, 1], c='red', marker='X', s=150, label='Centroids')
    ax1.set_title("Kết quả K-Means (Hard Clustering)")
    ax1.legend()
    ax1.axis('equal')
    ax1.grid(True, alpha=0.3)

    # Vẽ GMM
    for i in range(3):
        mask = labels_gmm == i
        ax2.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], alpha=0.5, s=20)
    ax2.scatter(means_gmm[:, 0], means_gmm[:, 1], c='red', marker='X', s=150, label='Means')
    ax2.set_title("Kết quả GMM (Soft Clustering)")
    ax2.legend()
    ax2.axis('equal')
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold')
    filename = 'assignment4_gmm_vs_kmeans.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"   Đã lưu biểu đồ so sánh: {filename}")
    plt.show()

def main():
    print("=" * 70)
    print("BÀI TẬP 4: TRIỂN KHAI GAUSSIAN MIXTURE MODEL (GMM)")
    print("=" * 70)
    
    # 1. Tạo dataset (Dùng dataset hình oval của Bài 3 để thấy sức mạnh GMM)
    print("\n[1] Tạo dataset phức tạp (có cụm hình oval)...")
    X = generate_complex_dataset(random_state=42)
    
    # 2. Huấn luyện K-Means để so sánh
    print("\n[2] Chạy K-Means để đối chiếu...")
    km = KMeans(n_clusters=3, random_state=42)
    km.fit(X)
    
    # 3. Huấn luyện GMM
    print("\n[3] Huấn luyện Gaussian Mixture Model (EM Algorithm)...")
    gmm = GaussianMixture(n_clusters=3, random_state=42)
    gmm.fit(X)
    
    print(f"    Số vòng lặp hội tụ: {gmm.n_iterations_}")
    print(f"    Log-Likelihood cuối cùng: {gmm.score(X):.4f}")
    
    # 4. Lấy nhãn dự đoán
    labels_km = km.labels_
    labels_gmm = gmm.predict(X)
    
    # 5. Vẽ so sánh
    plot_comparison(X, labels_km, labels_gmm, km.centroids_, gmm.means_, 
                    title="So sánh K-Means vs GMM trên dữ liệu non-spherical")

if __name__ == "__main__":
    main()