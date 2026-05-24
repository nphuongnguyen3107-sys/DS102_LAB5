"""
Các hàm để visualize kết quả phân cụm.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    title: str = "K-Means Clustering",
    save: bool = False,
    filename: str | None = None
):
    """
    Vẽ scatter plot của dữ liệu đã được phân cụm, kèm theo centroids.

    Args:
        X: Dữ liệu 2D, kích thước (n_samples, 2)
        labels: Nhãn cụm, kích thước (n_samples,)
        centroids: Tâm cụm, kích thước (n_clusters, 2)
        title: Tiêu đề biểu đồ
        save: Có lưu hình ảnh không
        filename: Tên file nếu lưu
    """
    plt.figure(figsize=(10, 8))
    
    # Vẽ từng cụm với màu khác nhau
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors):
        mask = labels == label
        plt.scatter(
            X[mask, 0], X[mask, 1],
            c=[color],
            label=f'Cụm {label}',
            alpha=0.6,
            s=30,
            edgecolors='black',
            linewidth=0.5
        )
    
    # Vẽ centroids
    plt.scatter(
        centroids[:, 0], centroids[:, 1],
        c='red',
        marker='X',
        s=200,
        label='Centroids',
        edgecolors='black',
        linewidth=1.5,
        zorder=3
    )
    
    plt.xlabel('X1', fontsize=12)
    plt.ylabel('X2', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.axis('equal')
    
    if save:
        if filename is None:
            filename = title.lower().replace(' ', '_') + '.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  → Đã lưu biểu đồ: {filename}")
    
    plt.show()


def compare_initializations(
    X: np.ndarray,
    results: list,
    title: str = "So sánh kết quả khởi tạo ngẫu nhiên",
    save: bool = False,
    filename: str | None = None
):
    """
    Vẽ so sánh kết quả của nhiều lần chạy với khởi tạo ngẫu nhiên khác nhau.

    Args:
        X: Dữ liệu 2D
        results: Danh sách các dict chứa 'labels', 'centroids', 'inertia'
        title: Tiêu đề
        save: Có lưu hình ảnh không
        filename: Tên file nếu lưu
    """
    n_runs = len(results)
    n_cols = min(3, n_runs)
    n_rows = (n_runs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_runs == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    
    axes = axes.flatten()
    
    for i, result in enumerate(results):
        ax = axes[i]
        labels = result['labels']
        centroids = result['centroids']
        inertia = result['inertia']
        
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for label, color in zip(unique_labels, colors):
            mask = labels == label
            ax.scatter(
                X[mask, 0], X[mask, 1],
                c=[color],
                alpha=0.6,
                s=20,
                edgecolors='black',
                linewidth=0.3
            )
        
        ax.scatter(
            centroids[:, 0], centroids[:, 1],
            c='red',
            marker='X',
            s=150,
            edgecolors='black',
            linewidth=1,
            zorder=3
        )
        
        ax.set_title(f'Lần chạy {i+1}\nInertia: {inertia:.2f}', fontsize=10)
        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_aspect('equal', adjustable='box')
    
    # Ẩn các subplot thừa
    for i in range(n_runs, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save:
        if filename is None:
            filename = title.lower().replace(' ', '_') + '.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  → Đã lưu biểu đồ so sánh: {filename}")
    
    plt.show()