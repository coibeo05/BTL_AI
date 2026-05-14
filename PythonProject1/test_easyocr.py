import easyocr
import cv2
import matplotlib.pyplot as plt

# =============================================
# Bước 1: Khởi tạo reader
# ['en'] = chỉ đọc tiếng Anh — đủ cho biển số VN
# gpu=False = dùng CPU (máy không có GPU)
# =============================================
reader = easyocr.Reader(['en'], gpu=False)

# =============================================
# Bước 2: Đọc ảnh biển số
# =============================================
img_path = "bien_so.jpg"  # thay bằng ảnh của bạn
img = cv2.imread(img_path)

# =============================================
# Bước 3: Chạy OCR
# =============================================
results = reader.readtext(img_path)

# =============================================
# Bước 4: In kết quả thô
# =============================================
print("=== KẾT QUẢ OCR THÔ ===")
for (bbox, text, conf) in results:
    print(f"Text      : {text}")
    print(f"Confidence: {conf:.1%}")
    print(f"Vị trí    : {bbox}")
    print()

# =============================================
# Bước 5: Vẽ kết quả lên ảnh
# =============================================
img_show = img.copy()
for (bbox, text, conf) in results:
    # bbox là 4 điểm góc: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    pts = [list(map(int, p)) for p in bbox]
    cv2.polylines(img_show, [__import__('numpy').array(pts)],
                  True, (0, 255, 0), 2)
    cv2.putText(img_show, f"{text} ({conf:.0%})",
                (pts[0][0], pts[0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

plt.figure(figsize=(10, 4))
plt.imshow(cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB))
plt.title("EasyOCR kết quả")
plt.axis('off')
plt.savefig("ocr_result.jpg")
plt.show()
print("Đã lưu: ocr_result.jpg")