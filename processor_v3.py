import cv2
import numpy as np
from processor_v2 import ImageProcessorOpt  # Kế thừa V2 để dùng lại model cached


class ImageProcessorUpgrade:
    @staticmethod
    def resize_image(image, max_width=800):
        return ImageProcessorOpt.resize_image(image, max_width)

    # --- THUẬT TOÁN MỚI: Tự động cân bằng trắng (Gray World) ---
    @staticmethod
    def simple_color_balance(img):
        # Giúp loại bỏ ám vàng/xanh của ảnh thiếu sáng
        result = img.copy()
        mean_b = np.mean(img[:, :, 0])
        mean_g = np.mean(img[:, :, 1])
        mean_r = np.mean(img[:, :, 2])
        avg = (mean_b + mean_g + mean_r) / 3

        # Scale từng kênh về mức trung bình xám
        result[:, :, 0] = np.clip(result[:, :, 0] * (avg / mean_b), 0, 255)
        result[:, :, 1] = np.clip(result[:, :, 1] * (avg / mean_g), 0, 255)
        result[:, :, 2] = np.clip(result[:, :, 2] * (avg / mean_r), 0, 255)
        return result

    # --- THUẬT TOÁN MỚI: Làm nét ảnh (Unsharp Masking) ---
    @staticmethod
    def unsharp_mask(image, sigma=1.0, strength=1.5):
        gaussian = cv2.GaussianBlur(image, (0, 0), sigma)
        sharp = cv2.addWeighted(image, 1.0 + strength, gaussian, -strength, 0)
        return np.clip(sharp, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_gamma_correction(image, gamma=0.5):
        # SỬA LẠI: Dùng trực tiếp gamma làm số mũ (không nghịch đảo 1/gamma nữa)
        # Nếu gamma < 1.0 (vd 0.5) -> Ảnh sáng lên
        # Nếu gamma > 1.0 (vd 2.0) -> Ảnh tối đi
        table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    @staticmethod
    def apply_clahe_lab(image, clip_limit=2.5):
        # Chuyển sang LAB để giữ màu sắc tốt hơn
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        cl = clahe.apply(l)  # Gán kết quả vào biến cl
        merged = cv2.merge((cl, a, b))  # Lúc này biến cl đã tồn tại

        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def apply_msrcr(img, sigma_list=[15, 80, 250], alpha=125, beta=46, G=192, b=-30):
        # Optimized Vectorized MSRCR
        img_float = img.astype(np.float32) + 1.0

        # MSR Part
        retinex = np.zeros_like(img_float)
        for sigma in sigma_list:
            blur = cv2.GaussianBlur(img_float, (0, 0), sigma)
            retinex += (np.log(img_float) - np.log(blur))
        retinex /= len(sigma_list)

        # Color Restoration Part
        sum_channels = np.sum(img_float, axis=2, keepdims=True)
        # Thêm epsilon để tránh chia cho 0
        color_restoration = beta * (np.log10(alpha * img_float) - np.log10(sum_channels + 1e-6))

        # Final formula
        msrcr = G * (retinex * color_restoration + b)

        # Normalize
        mean = np.mean(msrcr, axis=(0, 1), keepdims=True)
        std = np.std(msrcr, axis=(0, 1), keepdims=True)
        vmin, vmax = mean - 2.0 * std, mean + 2.0 * std

        msrcr = (msrcr - vmin) / (vmax - vmin + 1e-6) * 255
        return np.clip(msrcr, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_fusion(image):
        # 1. Auto Color Balance trước
        balanced = ImageProcessorUpgrade.simple_color_balance(image)

        # 2. Xử lý song song
        # Nhánh 1: CLAHE LAB (Chi tiết)
        img_clahe = ImageProcessorUpgrade.apply_clahe_lab(balanced, clip_limit=3.0)

        # Nhánh 2: Gamma (Độ sáng)
        img_gamma = ImageProcessorUpgrade.apply_gamma_correction(balanced, gamma=0.5)

        # 3. Trộn ảnh (Blend)
        # Tỷ lệ 60% chi tiết + 40% độ sáng
        blended = cv2.addWeighted(img_clahe, 0.6, img_gamma, 0.4, 0)

        # 4. Làm nét cuối cùng (Sharpen)
        final = ImageProcessorUpgrade.unsharp_mask(blended, strength=1.0)

        return final