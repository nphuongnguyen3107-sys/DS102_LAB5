"""
Bài tập 1: K-Means với các cụm có kích thước bằng nhau.
Dataset: 600 điểm từ 3 Gaussian phân tán khác nhau, cùng covariance (identity matrix).
Mục tiêu: Phân tích ảnh hưởng của việc khởi tạo centroid ngẫu nhiên.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))
from src.kmeans import KMeans


def generate_dataset_1(random_state: int | None = None) -> np.ndarray:
    """
    Tạo dataset cho Assignment 1:
    - 200 điểm từ N((2, 2), I)
    - 200 điểm từ N((8, 3), I)
    - 200 điểm từ N((3, 6), I)
    với I = ma trận đơn vị 2x2.
    Returns:
        X: Mảng numpy shape (600, 2)
    """
    rng = np.random.RandomState(random_state)
    
    means = np.array([
        [2.0, 2.0],   # Cụm 1
        [8.0, 3.0],   # Cụm 2
        [3.0, 6.0]    # Cụm 3
    ])
    
    cov = np.eye(2)  # Ma trận đơn vị
    n_points_per_cluster = 200
    
    data_clusters = []
    for mean in means:
        points = rng.multivariate_normal(mean, cov, n_points_per_cluster)
        data_clusters.append(points)
    
    X = np.vstack(data_clusters)
    return X

def plot_single_run(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray, 
                    inertia: float, n_iter: int, save: bool = False):
    """Vẽ kết quả của một lần chạy K-Means."""
    plt.figure(figsize=(10, 8))
    
    unique_labels = np.unique(labels)
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))
    
    # Vẽ các điểm dữ liệu theo cụm
    for label, color in zip(unique_labels, colors):
        mask = labels == label
        plt.scatter(
            X[mask, 0], X[mask, 1],
            c=[color],
            label=f'Cụm {label}',
            alpha=0.7,
            s=35,
            edgecolors='black',
            linewidth=0.5
        )
    
    # Vẽ centroids
    plt.scatter(
        centroids[:, 0], centroids[:, 1],
        c='red',
        marker='X',
        s=250,
        label='Centroids',
        edgecolors='black',
        linewidth=2,
        zorder=3
    )
    
    plt.xlabel('X₁', fontsize=13)
    plt.ylabel('X₂', fontsize=13)
    plt.title(
        f'K-Means Result (1 lần chạy)\n'
        f'Inertia: {inertia:.2f} | Số vòng lặp: {n_iter}',
        fontsize=14,
        fontweight='bold'
    )
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.axis('equal')
    
    if save:
        plt.savefig('assignment1.png', dpi=150, bbox_inches='tight')
        print("   Đã lưu: assignment1_single_run.png")
    
    plt.show()

def plot_multiple_runs_comparison(X: np.ndarray, results: list, save: bool = False):
    """Vẽ so sánh kết quả từ nhiều lần chạy với khởi tạo khác nhau."""
    n_runs = len(results)
    n_cols = 3
    n_rows = (n_runs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    if n_runs == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    
    axes_flat = axes.flatten()
    
    # Màu sắc cố định cho từng cụm (để so sánh dễ dàng)
    fixed_colors = plt.cm.tab10(np.linspace(0, 1, 3))
    
    for i, result in enumerate(results):
        ax = axes_flat[i]
        labels = result['labels']
        centroids = result['centroids']
        inertia = result['inertia']
        n_iter = result['iterations']
        
        # Vẽ các điểm
        for cluster_id in range(3):
            mask = labels == cluster_id
            ax.scatter(
                X[mask, 0], X[mask, 1],
                c=[fixed_colors[cluster_id]],
                alpha=0.6,
                s=25,
                edgecolors='black',
                linewidth=0.4
            )
        
        # Vẽ centroids
        ax.scatter(
            centroids[:, 0], centroids[:, 1],
            c='red',
            marker='X',
            s=150,
            edgecolors='black',
            linewidth=1.5,
            zorder=3
        )
        
        ax.set_title(
            f'Lần chạy {i+1}\n'
            f'Inertia: {inertia:.1f} | Vòng lặp: {n_iter}',
            fontsize=11,
            fontweight='medium'
        )
        ax.set_xlabel('X₁', fontsize=10)
        ax.set_ylabel('X₂', fontsize=10)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.set_aspect('equal', adjustable='box')
    
    # Ẩn các subplot thừa
    for i in range(n_runs, len(axes_flat)):
        axes_flat[i].set_visible(False)
    
    plt.suptitle(
        'Ảnh hưởng của Khởi tạo Ngẫu nhiên (5 lần chạy khác nhau)',
        fontsize=15,
        fontweight='bold',
        y=1.02
    )
    plt.tight_layout()
    
    if save:
        plt.savefig('assignment1_multiple_runs.png', dpi=150, bbox_inches='tight')
        print("  Đã lưu: assignment1_multiple_runs.png")
    
    plt.show()


def analyze_cluster_distribution(labels: np.ndarray, n_clusters: int = 3):
    """Phân tích phân bố số điểm trong mỗi cụm."""
    print("\n--- Phân bố điểm trong các cụm ---")
    for k in range(n_clusters):
        count = np.sum(labels == k)
        percentage = (count / len(labels)) * 100
        print(f"  Cụm {k}: {count:4d} điểm ({percentage:5.1f}%)")


def main():
    print("=" * 70)
    print("BÀI TẬP 1: K-MEANS VỚI CÁC CỤM CÙNG KÍCH THƯỚC")
    print("=" * 70)
    print("\n[1] Tạo dataset với 3 cụm, mỗi cụm 200 điểm:")
    X = generate_dataset_1(random_state=42)
    print(f"    Kích thước: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng")
    print(f"    Phạm vi X₁: [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}]")
    print(f"    Phạm vi X₂: [{X[:, 1].min():.2f}, {X[:, 1].max():.2f}]")
    print("\n[2] Huấn luyện K-Means (một lần chạy với random_state=42):")
    kmeans_single = KMeans(n_clusters=3, max_iter=100, random_state=42, tol=1e-4)
    kmeans_single.fit(X)

    print(f"    Số vòng lặp thực tế: {kmeans_single.n_iterations_}")
    print(f"    Inertia (SSE): {kmeans_single.inertia_:.4f}")
    print(f"    Centroids:")
    for i, centroid in enumerate(kmeans_single.centroids_):
        print(f"      Cụm {i}: ({centroid[0]:.3f}, {centroid[1]:.3f})")
    
    analyze_cluster_distribution(kmeans_single.labels_)
    
    # Vẽ biểu đồ
    plot_single_run(
        X, 
        kmeans_single.labels_, 
        kmeans_single.centroids_,
        inertia=kmeans_single.inertia_,
        n_iter=kmeans_single.n_iterations_,
        save=True
    )
    
    print("\n[3] Phân tích ảnh hưởng của khởi tạo centroid ngẫu nhiên:")
    print(f"    Chạy K-Means 5 lần với các random_state khác nhau (0-4)...")
    
    n_runs = 5
    results = []
    
    for run_id in range(n_runs):
        kmeans = KMeans(n_clusters=3, max_iter=100, random_state=run_id)
        kmeans.fit(X)
        
        result = {
            'run_id': run_id + 1,
            'labels': kmeans.labels_.copy(),
            'centroids': kmeans.centroids_.copy(),
            'inertia': kmeans.inertia_,
            'iterations': kmeans.n_iterations_
        }
        results.append(result)
        
        print(f"    Lần {run_id+1}: Inertia = {kmeans.inertia_:.4f}, "
              f"Vòng lặp = {kmeans.n_iterations_}")
    
    # Thống kê
    inertias = [r['inertia'] for r in results]
    iterations = [r['iterations'] for r in results]
    
    print(f"\n    Thống kê qua {n_runs} lần chạy:")
    print(f"      Inertia:  Min = {min(inertias):.4f}, "
          f"Max = {max(inertias):.4f}, Trung bình = {np.mean(inertias):.4f}, "
          f"Độ lệch chuẩn = {np.std(inertias):.4f}")
    print(f"      Vòng lặp: Min = {min(iterations)}, "
          f"Max = {max(iterations)}, Trung bình = {np.mean(iterations):.1f}")
    
    # Vẽ biểu đồ so sánh
    plot_multiple_runs_comparison(X, results, save=True)
    
if __name__ == "__main__":
    # Cấu hình matplotlib để hiển thị đúng tiếng Việt (nếu cần)
    plt.rcParams['font.family'] = 'DejaVu Sans'
    main()