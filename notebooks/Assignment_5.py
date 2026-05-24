"""
Bài tập 5 (Phiên bản Nâng cao): Lọc nền ảnh bằng GMM kết hợp Tọa độ không gian 
và Thuật toán Loang màu (DFS) để xóa nhiễu tuyệt đối.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from PIL import Image

# Xử lý đường dẫn để import từ src
root_dir = Path(__file__).resolve().parent
if root_dir.name == 'notebooks':
    root_dir = root_dir.parent
sys.path.insert(0, str(root_dir))

from src.gmm import GaussianMixture

def remove_background_advanced(image_path: str, n_clusters: int = 6, spatial_weight: float = 0.005, target_coord: tuple = None):
    """
    Tách nền nâng cao:
    1. Dùng RGB + Tọa độ (X, Y) để huấn luyện GMM.
    2. Dùng Heuristic màu sắc để xác định cụm nền.
    3. Dùng DFS (Loang màu) để xóa các vùng nhiễu cụ thể.
    """
    # 1. Đọc ảnh và chuẩn bị dữ liệu
    print(" Đang tải ảnh và chuẩn bị dữ liệu...")
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img)
    h, w, _ = img_np.shape

    # --- TỐI ƯU 1: Downsampling để chạy nhanh hơn ---
    # Resize ảnh nhỏ lại để huấn luyện GMM (tiết kiệm RAM và thời gian)
    scale = 0.2
    small_img = img.resize((int(w * scale), int(h * scale)))
    small_img_np = np.array(small_img)
    h_s, w_s, _ = small_img_np.shape

    # Tạo tọa độ X, Y chuẩn hóa [0, 1] cho ảnh nhỏ
    x_s, y_s = np.meshgrid(np.linspace(0, 1, w_s), np.linspace(0, 1, h_s))
    rgb_train = small_img_np.reshape(-1, 3) / 255.0
    xy_train = np.column_stack((x_s.flatten(), y_s.flatten()))
    
    # Kết hợp RGB và XY: Dữ liệu huấn luyện giờ có 5 đặc trưng (R, G, B, X, Y)
    X_train = np.hstack((rgb_train, xy_train * spatial_weight))

    # Chuẩn bị dữ liệu full-res để predict
    x_f, y_f = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    rgb_full = img_np.reshape(-1, 3) / 255.0
    xy_full = np.column_stack((x_f.flatten(), y_f.flatten()))
    X_full = np.hstack((rgb_full, xy_full * spatial_weight))

    # 2. Huấn luyện GMM
    print(f" Đang huấn luyện GMM với {n_clusters} cụm...")
    gmm = GaussianMixture(n_clusters=n_clusters, max_iter=50, random_state=42)
    gmm.fit(X_train)

    # 3. Dự đoán nhãn cho toàn bộ ảnh
    print(" Đang phân loại các pixel...")
    labels = gmm.predict(X_full)
    segmented = labels.reshape(h, w)

    # 4. Xây dựng Mask xóa nền
    # Mặc định giữ lại tất cả (True = Foreground)
    mask = np.ones((h, w), dtype=bool)
    
    # --- BƯỚC 4.1: Xóa theo Heuristic màu xanh (Nền cỏ) ---
    print(" Đang loại bỏ các cụm màu nền...")
    bg_clusters = []
    means = gmm.means_
    for k in range(n_clusters):
        r, g, b = means[k, 0], means[k, 1], means[k, 2]
        # Nếu màu Xanh lá (G) vượt trội hơn Đỏ (R) và Xanh dương (B) -> là cỏ
        if g > r * 1.1 and g > b * 1.1:
            bg_clusters.append(k)
            
    if not bg_clusters: # Nếu không tìm thấy màu xanh rõ rệt, lấy 2 cụm lớn nhất
        counts = np.bincount(labels)
        bg_clusters = np.argsort(counts)[-2:].tolist()
        
    for bg_c in bg_clusters:
        mask = mask & (segmented != bg_c)

    # --- BƯỚC 4.2: Xóa nhiễu bằng thuật toán Loang màu (DFS) ---
    if target_coord is not None:
        tx, ty = target_coord
        if 0 <= tx < w and 0 <= ty < h:
            target_cluster = segmented[ty, tx]
            print(f" Đang xóa vùng nhiễu tại ({tx}, {ty}) thuộc Cụm ID: {target_cluster}")
            
            region_mask = np.zeros((h, w), dtype=bool)
            stack = [(ty, tx)]
            region_mask[ty, tx] = True
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            
            while stack:
                cy, cx = stack.pop()
                for dy, dx in directions:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        if not region_mask[ny, nx] and segmented[ny, nx] == target_cluster:
                            region_mask[ny, nx] = True
                            stack.append((ny, nx))
            
            # Khoét bỏ vùng vừa loang được khỏi mask
            mask[region_mask] = False

    # 5. Tạo ảnh kết quả (Nền đen và Nền trắng)
    print(" Đang xuất ảnh kết quả...")
    result_black = np.zeros_like(img_np)
    for i in range(3):
        result_black[:, :, i] = img_np[:, :, i] * mask

    result_white = np.ones_like(img_np) * 255
    for i in range(3):
        result_white[:, :, i] = np.where(mask, img_np[:, :, i], 255)

    # 6. Trực quan hóa
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(img_np)
    axes[0].set_title("Ảnh gốc")
    axes[0].axis('off')

    axes[1].imshow(segmented, cmap='tab20')
    axes[1].set_title(f"Phân cụm GMM (k={n_clusters})")
    axes[1].axis('off')

    axes[2].imshow(result_black)
    axes[2].set_title("Kết quả (Nền đen)")
    axes[2].axis('off')

    axes[3].imshow(result_white)
    axes[3].set_title("Kết quả (Nền trắng)")
    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig('assignment5_final_result.png', dpi=150)
    print("   Đã lưu kết quả: assignment5_final_result.png")
    plt.show()

    return result_black, result_white

def main():
    print("=" * 70)
    print("BÀI TẬP 5 (ADVANCED): LỌC NỀN GMM + TỌA ĐỘ + LOANG MÀU")
    print("=" * 70)
    
    # 1. Đường dẫn ảnh
    image_path = 'data/cow.jpg' 
    
    # 2. Tọa độ vùng nhiễu bạn muốn xóa (Hãy thay đổi tọa độ này dựa trên ảnh của bạn)
    # Ví dụ: (25, 150) nghĩa là x=25, y=150
    target_point = (25, 150) 
    
    try:
        remove_background_advanced(
            image_path=image_path, 
            n_clusters=8,          # Tăng số cụm để phân tách màu mịn hơn
            spatial_weight=0.002,  # Trọng số tọa độ (càng nhỏ càng ít phụ thuộc vị trí)
            target_coord=target_point
        )
        print("\n" + "=" * 70)
        print(" HOÀN THÀNH BÀI TẬP 5")
        print("=" * 70)
    except Exception as e:
        print(f" Lỗi: {e}")

if __name__ == "__main__":
    main()