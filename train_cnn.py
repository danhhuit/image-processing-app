import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import glob
from model import LowLightCNN

# --- CẤU HÌNH ---
LOW_DIR = "data/low/"
HIGH_DIR = "data/high/"
BATCH_SIZE = 4  # Nếu CPU yếu thì giảm xuống 2
LR = 0.001
EPOCHS = 50

class PairedDataset(Dataset):
    def __init__(self, low_dir, high_dir):
        self.low_paths = glob.glob(os.path.join(low_dir, "*.*"))
        self.high_dir = high_dir
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)), # Resize nhỏ để train CPU cho nhanh
            transforms.ToTensor()
        ])
        print(f"Dataset: Tìm thấy {len(self.low_paths)} cặp ảnh.")

    def __len__(self):
        return len(self.low_paths)

    def __getitem__(self, idx):
        low_path = self.low_paths[idx]
        filename = os.path.basename(low_path)
        high_path = os.path.join(self.high_dir, filename)

        img_low = Image.open(low_path).convert('RGB')
        img_high = Image.open(high_path).convert('RGB')

        return self.transform(img_low), self.transform(img_high)

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang train CNN trên: {device}")

    model = LowLightCNN().to(device)
    model.train()

    # Hàm Loss đơn giản: MSE (So sánh sự khác biệt giữa ảnh Output và ảnh Gốc)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    dataset = PairedDataset(LOW_DIR, HIGH_DIR)
    if len(dataset) == 0:
        print("Lỗi: Không tìm thấy ảnh. Hãy kiểm tra folder data/low và data/high")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print("Bắt đầu train...")
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for low_img, high_img in dataloader:
            low_img, high_img = low_img.to(device), high_img.to(device)

            # 1. Chạy model
            output = model(low_img)

            # 2. Tính lỗi (So với ảnh High chuẩn)
            loss = criterion(output, high_img)

            # 3. Học (Cập nhật trọng số)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss/len(dataloader):.6f}")

        # Lưu model mỗi 10 vòng
        if (epoch+1) % 10 == 0:
            torch.save(model.state_dict(), "cnn_model.pth")
            print("--> Đã lưu: cnn_model.pth")

if __name__ == "__main__":
    train()