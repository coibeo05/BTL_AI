# pip install ultralytics opencv-python numpy matplotlib
# Chạy file này để thấy Classification vs Detection

from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# =============================================
# TẠO ẢNH GIẢ LẬP bãi xe (nếu chưa có ảnh thật)
# =============================================
def tao_anh_bai_xe():
    img = np.ones((480, 640, 3), dtype=np.uint8) * 200  # nền xám
    cv2.rectangle(img, (0, 0), (640, 480), (180, 180, 180), -1)

    xe_list = [
        {"vi_tri": (30,  60,  180, 120), "bien_so": "51A-12345", "mau": (150, 180, 220)},
        {"vi_tri": (230, 55,  390, 115), "bien_so": "30H-56789", "mau": (180, 210, 160)},
        {"vi_tri": (420, 62,  590, 118), "bien_so": "29A-99001", "mau": (220, 180, 160)},
        {"vi_tri": (50,  230, 200, 300), "bien_so": "43B-11234", "mau": (200, 160, 210)},
        {"vi_tri": (240, 225, 400, 295), "bien_so": "36A-77321", "mau": (160, 200, 220)},
    ]

    for xe in xe_list:
        x1, y1, x2, y2 = xe["vi_tri"]
        # Vẽ thân xe
        cv2.rectangle(img, (x1, y1), (x2, y2), xe["mau"], -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (100, 100, 100), 1)
        # Vẽ biển số
        bx1, bx2 = x1 + 20, x2 - 20
        by1, by2 = y2 - 30, y2 - 10
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (240, 240, 180), -1)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 0, 0), 1)
        cv2.putText(img, xe["bien_so"], (bx1 + 3, by2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

    cv2.imwrite("bai_xe.jpg", img)
    return img, xe_list

# =============================================
# PHẦN 1: IMAGE CLASSIFICATION
# → Chỉ hỏi "ảnh này là gì?"
# → Không biết vị trí, không biết có mấy xe
# =============================================
def demo_classification(img):
    model = YOLO("yolov8n-cls.pt")   # model classification
    results = model(img, verbose=False)

    print("\n" + "="*50)
    print("CLASSIFICATION — Hỏi: ảnh này là gì?")
    print("="*50)
    print(f"Top 3 dự đoán:")
    top5 = results[0].probs.top5
    top5conf = results[0].probs.top5conf.tolist()
    names = results[0].names
    for i in range(3):
        print(f"  {i+1}. {names[top5[i]]:<20} {top5conf[i]:.1%}")
    print()
    print("⚠ Chỉ cho 1 nhãn cho toàn bộ ảnh.")
    print("⚠ Không biết xe nào ở đâu.")
    print("⚠ Không dùng được để crop biển số!")

    return results[0]

# =============================================
# PHẦN 2: OBJECT DETECTION (YOLO)
# → Hỏi "cái gì, ở đâu, bao nhiêu?"
# → Cho bounding box từng vật thể
# =============================================
def demo_detection(img):
    model = YOLO("yolov8n.pt")       # model detection
    results = model(img, conf=0.25, verbose=False)

    print("\n" + "="*50)
    print("OBJECT DETECTION — Hỏi: cái gì, ở đâu?")
    print("="*50)
    boxes = results[0].boxes
    print(f"Phát hiện được: {len(boxes)} vật thể\n")

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        name = results[0].names[int(box.cls[0])]
        print(f"  Vật thể #{i+1}: {name}")
        print(f"    Confidence : {conf:.1%}")
        print(f"    Bounding box: ({x1},{y1}) → ({x2},{y2})")
        print(f"    Kích thước  : {x2-x1}×{y2-y1} px")
        print()

    print("✓ Biết chính xác vị trí từng xe")
    print("✓ Có thể crop từng xe riêng để đưa vào OCR")
    return results[0]

# =============================================
# PHẦN 3: VISUALIZE — thấy rõ sự khác biệt
# =============================================
def visualize(img_orig, xe_list, det_result):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Classification vs Object Detection — Bãi giữ xe", fontsize=13)

    # --- Ảnh gốc ---
    axes[0].imshow(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Ảnh gốc\n(Camera chụp)")
    axes[0].axis('off')

    # --- Classification: chỉ đoán 1 nhãn cho cả ảnh ---
    axes[1].imshow(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Classification\n→ Chỉ biết: 'có xe' (không biết ở đâu)")
    # Highlight toàn ảnh
    rect = patches.Rectangle((0, 0), img_orig.shape[1], img_orig.shape[0],
                               linewidth=2, edgecolor='orange',
                               facecolor='orange', alpha=0.15)
    axes[1].add_patch(rect)
    axes[1].text(320, 240, "? xe\n? biển số\n? vị trí",
                 ha='center', va='center', fontsize=12,
                 color='darkred', fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[1].axis('off')

    # --- Detection: bounding box từng vật thể ---
    img_det = img_orig.copy()
    axes[2].imshow(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Object Detection (YOLO)\n→ Biết vị trí từng xe, có thể crop biển số")

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    for i, xe in enumerate(xe_list):
        x1, y1, x2, y2 = xe["vi_tri"]
        color = colors[i % len(colors)]
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                   linewidth=2.5, edgecolor=color,
                                   facecolor=color, alpha=0.15)
        axes[2].add_patch(rect)
        axes[2].text(x1+4, y1+14, f"xe #{i+1}  ✓",
                     fontsize=8, color='white', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.9))
        # Chỉ vào biển số
        bx = (x1 + x2) // 2
        by = y2 - 20
        axes[2].annotate(xe["bien_so"],
                         xy=(bx, by), xytext=(bx, by - 35),
                         fontsize=7, ha='center', color='black',
                         arrowprops=dict(arrowstyle='->', color='black', lw=1),
                         bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.9))
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig("cls_vs_det.png", dpi=130, bbox_inches='tight')
    plt.show()
    print("\nĐã lưu: cls_vs_det.png")

# =============================================
# CHẠY DEMO
# =============================================
if __name__ == "__main__":
    print("Tạo ảnh bãi xe giả lập...")
    img, xe_list = tao_anh_bai_xe()

    # Phần 1: Classification
    demo_classification(img)

    # Phần 2: Detection
    det_result = demo_detection(img)

    # Phần 3: So sánh trực quan
    visualize(img, xe_list, det_result)