import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
from PIL import Image
import glob
from model import DCE_Net
import loss

# --- CẤU HÌNH ---
TRAIN_DIR = "data/train_data/"
BATCH_SIZE = 2  # Nếu máy yếu hoặc báo lỗi Memory thì giảm xuống 4 hoặc 2
LR = 0.0001
EPOCHS = 100
WEIGHT_DECAY = 0.0001


class LowLightDataset(Dataset):
    def __init__(self, img_dir):
        self.img_list = glob.glob(os.path.join(img_dir, "*.*"))
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        print(f"Đã tìm thấy {len(self.img_list)} ảnh để train.")

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img_path = self.img_list[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        return img


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang train trên: {device}")

    model = DCE_Net().to(device)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # --- ĐÃ SỬA: Thêm .to(device) để Loss chạy đúng thiết bị ---
    L_color = loss.L_color().to(device)
    L_spa = loss.L_spa().to(device)
    L_exp = loss.L_exp(16, 0.6).to(device)
    L_tv = loss.L_TV().to(device)

    dataset = LowLightDataset(TRAIN_DIR)
    if len(dataset) == 0:
        print("Lỗi: Không tìm thấy ảnh trong thư mục data/train_data/")
        return

    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    for epoch in range(EPOCHS):
        epoch_loss = 0
        for i, img_lowlight in enumerate(train_loader):
            img_lowlight = img_lowlight.to(device)

            enhanced_image, A = model(img_lowlight)

            loss_tv = L_tv(A)
            loss_spa = torch.mean(L_spa(img_lowlight, enhanced_image))
            loss_col = torch.mean(L_color(enhanced_image))
            loss_exp = torch.mean(L_exp(enhanced_image))

            loss_total = 1600 * loss_tv + loss_spa + 5 * loss_col + 10 * loss_exp

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            epoch_loss += loss_total.item()

        print(f"Epoch [{epoch}/{EPOCHS - 1}] - Loss: {epoch_loss / len(train_loader):.4f}")

        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            torch.save(model.state_dict(), f"Epoch{epoch}.pth")
            print(f"--> Đã lưu model: Epoch{epoch}.pth")


if __name__ == '__main__':
    train()