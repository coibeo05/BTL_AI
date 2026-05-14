from ultralytics import YOLO
import cv2

# ================================================
# Bước 1: Load model pretrained
# yolov8n = nano (nhỏ nhất, nhanh nhất, ~6MB)
# Lần đầu chạy sẽ tự download
# ================================================
model = YOLO("yolov8n.pt")

# ================================================
# Bước 2: Chạy inference
# ================================================
results = model(
    source="bien_so.jpg",
    conf=0.25,    # chỉ giữ detection > 25% confidence
    iou=0.45,     # NMS threshold
    save=True,    # lưu ảnh kết quả có bounding box
)

# ================================================
# Bước 3: In output ra để hiểu
# ================================================
for result in results:
    print(f"Số vật thể phát hiện: {len(result.boxes)}")
    print()

    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf  = float(box.conf[0])
        cls   = int(box.cls[0])
        name  = model.names[cls]

        print(f"Vật thể #{i+1}")
        print(f"  Class      : {name}")
        print(f"  Confidence : {conf:.1%}")
        print(f"  Box        : ({x1}, {y1}) → ({x2}, {y2})")
        print(f"  Kích thước : {x2-x1} x {y2-y1} px")
        print()

# ================================================
# Bước 4: Crop vùng biển số → chuẩn bị cho OCR
# ================================================
img = cv2.imread("bien_so.jpg")

for i, box in enumerate(results[0].boxes):
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    name = model.names[int(box.cls[0])]

    # Crop vùng đó ra
    crop = img[y1:y2, x1:x2]
    filename = f"crop_{i+1}_{name}.jpg"
    cv2.imwrite(filename, crop)
    print(f"Đã lưu crop: {filename}")

print("\nẢnh kết quả có bounding box: runs/detect/predict/")