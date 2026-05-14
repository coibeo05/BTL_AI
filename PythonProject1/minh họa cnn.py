import torch
import torch.nn as nn


# CNN đơn giản để nhận dạng chữ số
class CNNDonGian(nn.Module):
    def __init__(self):
        super().__init__()

        # Bước 1: Conv Layer — 1 bộ lọc input → 32 feature maps
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)

        # Bước 2: Pooling — thu nhỏ ảnh còn 1/2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bước 3: Fully Connected — 32 * 14 * 14 → 10 classes (0-9)
        self.fc = nn.Linear(32 * 14 * 14, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        # x shape: (batch, 1, 28, 28) — ảnh 28x28 pixel grayscale
        x = self.relu(self.conv1(x))  # → (batch, 32, 28, 28)
        x = self.pool(x)  # → (batch, 32, 14, 14)
        x = x.view(x.size(0), -1)  # → (batch, 6272) — dàn phẳng
        x = self.fc(x)  # → (batch, 10) — 10 chữ số
        return x


# Tạo model và xem cấu trúc
model = CNNDonGian()
print(model)

# Thử chạy với ảnh giả (1 ảnh, 1 kênh màu, 28x28 pixel)
anh_gia = torch.randn(1, 1, 28, 28)
ket_qua = model(anh_gia)
print(f"Shape output: {ket_qua.shape}")  # → torch.Size([1, 10])