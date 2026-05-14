import cv2
import easyocr
import numpy as np
import matplotlib.pyplot as plt

def tien_xu_ly_anh(img):
    """
    Tiền xử lý ảnh biển số trước khi đưa vào OCR
    Input : ảnh BGR (từ cv2.imread)
    Output: ảnh đã xử lý
    """
    # Bước 1: Resize to 2x — biển số nhỏ → phóng to cho OCR đọc rõ hơn
    img = cv2.resize(img, None, fx=2, fy=2,
                     interpolation=cv2.INTER_CUBIC)

    # Bước 2: Chuyển sang grayscale — loại bỏ màu sắc không cần thiết
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Bước 3: Tăng contrast bằng CLAHE
    # CLAHE = tăng sáng cục bộ, chữ tối nền sáng sẽ rõ hơn
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Bước 4: Giảm nhiễu nhẹ — làm mịn ảnh trước khi threshold
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    # Bước 5: Threshold — chuyển sang ảnh đen trắng
    # OCR đọc chữ đen nền trắng tốt nhất
    _, thresh = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh

# =============================================
# TEST: So sánh OCR trước và sau tiền xử lý
# =============================================
reader = easyocr.Reader(['en'], gpu=False)

# Dùng ảnh biển số crop sẵn
# Nếu chưa có crop, dùng tạm ảnh gốc
img_path = "bien_so.jpg"
img = cv2.imread(img_path)

# --- Trước xử lý ---
print("=== TRƯỚC TIỀN XỬ LÝ ===")
results_truoc = reader.readtext(img_path)
for (bbox, text, conf) in results_truoc:
    print(f"Text: {text}  |  Confidence: {conf:.1%}")

# --- Sau xử lý ---
print("\n=== SAU TIỀN XỬ LÝ ===")
img_processed = tien_xu_ly_anh(img)
results_sau = reader.readtext(img_processed)
for (bbox, text, conf) in results_sau:
    print(f"Text: {text}  |  Confidence: {conf:.1%}")

# --- Hiển thị so sánh ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("Ảnh gốc")
axes[0].axis('off')

axes[1].imshow(cv2.cvtColor(
    cv2.resize(img, None, fx=2, fy=2), cv2.COLOR_BGR2RGB))
axes[1].set_title("Sau resize 2x")
axes[1].axis('off')

axes[2].imshow(img_processed, cmap='gray')
axes[2].set_title("Sau tiền xử lý đầy đủ")
axes[2].axis('off')

plt.tight_layout()
plt.savefig("tien_xu_ly_ket_qua.jpg")
plt.show()
print("\nĐã lưu: tien_xu_ly_ket_qua.jpg")