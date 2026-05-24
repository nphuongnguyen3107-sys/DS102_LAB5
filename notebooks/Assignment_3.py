"""
Bài tập 3: K-Means với phân phối Gaussian có Covariance khác nhau.
File: assignment_3_covariance_effect.py

Dataset: 600 điểm:
- 200 điểm từ N((2, 2), I)
- 200 điểm từ N((8, 3), I)
- 200 điểm từ N((3, 6), Σ₂) với Σ₂ = [[10, 0], [0, 1]]

Mục tiêu: Phân tích sự ảnh hưởng của hình dạng cụm (covariance) đến hiệu năng K-Means.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Xử lý đường dẫn để import từ src bất kể file chạy ở đâu
root_dir = Path(__file__).resolve().parent
if root_dir.name == 'notebooks':
    root_dir = root_dir.parent

sys.path.insert(0, str(root_dir))
from src.kmeans import KMeans

def generate_dataset_3(random_state: int | None = None) -> np.ndarray:
    """Tạo dataset cho Assignment 3 với covariance khác nhau."""
    rng = np.random.RandomState(random_state)
    
    means = np.array([[2.0, 2.0], [8.0, 3.0], [3.0, 6.0]])
    
    # Định nghĩa các ma trận hiệp phương sai
    cov1 = np.eye(2) # Ma trận đơn vị cho cụm 1 và 2 (Hình tròn)
    cov2 = np.array([[10.0, 0.0], 
                     [0.0, 1.0]]) # Cụm 3 bị kéo dẹt theo trục X (Hình oval)
    
    covs = [cov1, cov1, cov2]
    n_points = 200
    
    data_clusters = []
    for mean, cov in zip(means, covs):
        points = rng.multivariate_normal(mean, cov, n_points)
        data_clusters.append(points)
    
    return np.vstack(data_clusters)

def plot_result(X, labels, centroids, title):
    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors):
        mask = labels == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[color], label=f'Cụm {label}', alpha=0.5, s=20)
    
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids', edgecolors='black')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    if np.save:
        filename = 'assignment3_covariance_effect.png' 
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"   Đã lưu biểu đồ: {filename}")
        
    plt.show()
def main():
    print("=" * 70)
    print("BÀI TẬP 3: K-MEANS VỚI PHÂN PHỐI GAUSSIAN KHÁC NHAU")
    print("=" * 70)
    
    # 1. Tạo dataset
    print("\n[1] Tạo dataset (Cụm 3 có covariance Σ₂ = [[10, 0], [0, 1]])...")
    X = generate_dataset_3(random_state=42)
    print(f"    Tổng số mẫu: {X.shape[0]}")
    
    # 2. Chạy K-Means
    print("\n[2] Huấn luyện K-Means...")
    kmeans = KMeans(n_clusters=3, max_iter=100, random_state=42)
    kmeans.fit(X)
    
    print(f"    Số vòng lặp hội tụ: {kmeans.n_iterations_}")
    print(f"    Inertia (SSE): {kmeans.inertia_:.4f}")
    
    # 3. Phân tích số lượng điểm mỗi cụm
    print("\n--- Phân tích phân bố điểm ---")
    for k in range(3):
        count = np.sum(kmeans.labels_ == k)
        print(f"  Cụm {k}: {count} điểm")
    
    # 4. Vẽ kết quả
    plot_result(X, kmeans.labels_, kmeans.centroids_, 
                title="K-Means Result (Assignment 3 Covariance Effect)")

if __name__ == "__main__":
    main()