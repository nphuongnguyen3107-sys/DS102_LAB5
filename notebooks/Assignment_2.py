"""
Bài tập 2: K-Means với các cụm có kích thước khác nhau.
Dataset: 2400 điểm:
- 1200 điểm từ N((2, 2), I)
- 200 điểm từ N((8, 3), I)
- 1000 điểm từ N((3, 6), I)
Mục tiêu: Phân tích ảnh hưởng của kích thước cụm khác nhau đến hiệu năng K-Means.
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

def generate_dataset_2(random_state: int | None = None) -> np.ndarray:
    """Tạo dataset cho Assignment 2 với kích thước cụm không đều."""
    rng = np.random.RandomState(random_state)
    means = np.array([[2.0, 2.0], [8.0, 3.0], [3.0, 6.0]])
    cov = np.eye(2)
    n_points_list = [1200, 200, 1000] # Kích thước khác nhau
    
    data_clusters = []
    for mean, n in zip(means, n_points_list):
        points = rng.multivariate_normal(mean, cov, n)
        data_clusters.append(points)
    
    return np.vstack(data_clusters)

def plot_result(X, labels, centroids, title, save=True):
    """Vẽ kết quả phân cụm và lưu file."""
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
    
    if save:
        filename = 'assignment2_imbalanced_sizes.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  ✓ Đã lưu biểu đồ: {filename}")
        
    plt.show() # LUÔN gọi show() cuối cùng sau khi đã save

def main():
    print("=" * 70)
    print("BÀI TẬP 2: K-MEANS VỚI KÍCH THƯỚC CỤM KHÁC NHAU")
    print("=" * 70)
    
    # 1. Tạo dataset
    print("\n[1] Tạo dataset (1200, 200, 1000 điểm)...")
    X = generate_dataset_2(random_state=42)
    print(f"    Tổng số mẫu: {X.shape[0]}")
    
    # 2. Chạy K-Means
    print("\n[2] Huấn luyện K-Means...")
    kmeans = KMeans(n_clusters=3, max_iter=100, random_state=42)
    kmeans.fit(X)
    
    print(f"    Số vòng lặp hội tụ: {kmeans.n_iterations_}")
    print(f"    Inertia (SSE): {kmeans.inertia_:.4f}")
    
    # 3. Phân tích số lượng điểm mỗi cụm tìm được
    print("\n--- Phân tích phân bố điểm sau phân cụm ---")
    for k in range(3):
        count = np.sum(kmeans.labels_ == k)
        print(f"  Cụm {k}: {count} điểm")
    
    # 4. Vẽ kết quả
    plot_result(X, kmeans.labels_, kmeans.centroids_, 
                title="K-Means Result (Assignment 2: Cluster Sizes)", 
                save=True)

    # Phần nhận xét bổ sung cho báo cáo
    print("\n" + "=" * 70)
    print("NHẬN XÉT VỀ KÍCH THƯỚC CỤM")
    print("=" * 70)
    print("K-Means cố gắng tối thiểu hóa SSE. Khi có một cụm quá lớn,")
    print("tâm của nó sẽ bị kéo mạnh về phía mật độ dữ liệu cao nhất.")
    print("Điều này có thể khiến ranh giới phân chia bị lệch so với thực tế.")
    print("=" * 70)

if __name__ == "__main__":
    main()