import cv2
import numpy as np
import torch
import math
import os
from skimage.metrics import structural_similarity as ssim
from skimage.measure import shannon_entropy
from model import DCE_Net, LowLightCNN


class ImageProcessor:
    @staticmethod
    def resize_image(image, max_width=800):
        h, w = image.shape[:2]
        if w > max_width:
            scale = max_width / w
            new_h = int(h * scale)
            return cv2.resize(image, (max_width, new_h), interpolation=cv2.INTER_AREA)
        return image

    @staticmethod
    def apply_grayscale(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def apply_gaussian_blur(image, ksize=3):
        if ksize % 2 == 0: ksize += 1
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    @staticmethod
    def apply_median_filter(image, ksize=3):
        if ksize % 2 == 0: ksize += 1
        return cv2.medianBlur(image, ksize)

    @staticmethod
    def apply_he(image):
        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    @staticmethod
    def apply_clahe(image, clip_limit=2.0):
        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    @staticmethod
    def homomorphic_filter(img, d0=30, r1=1.0, rh=2.0, c=2):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        img_float = np.float32(v_channel)
        img_log = np.log1p(img_float)

        dft_shift = np.fft.fftshift(np.fft.fft2(img_log))
        rows, cols = v_channel.shape
        crow, ccol = rows // 2, cols // 2
        u, v = np.meshgrid(np.linspace(-ccol, cols - ccol - 1, cols), np.linspace(-crow, rows - crow - 1, rows))
        d_uv = np.sqrt(u ** 2 + v ** 2)

        mask = (rh - r1) * (1 - np.exp(-c * (d_uv ** 2 / (d0 ** 2)))) + r1
        img_back = np.real(np.fft.ifft2(np.fft.ifftshift(dft_shift * mask)))
        img_exp = np.expm1(img_back)

        img_out = cv2.normalize(img_exp, None, 0, 255, cv2.NORM_MINMAX)
        hsv[:, :, 2] = np.uint8(img_out)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    @staticmethod
    def single_scale_retinex(img, sigma):
        """Hàm hỗ trợ tính SSR cho 1 kênh màu"""
        return np.log10(img + 1.0) - np.log10(cv2.GaussianBlur(img, (0, 0), sigma) + 1.0)

    @staticmethod
    def apply_ssr(img, sigma=80):
        """Single Scale Retinex (SSR)"""
        img_float = np.float64(img) + 1.0
        img_retinex = np.zeros_like(img_float)
        for i in range(3):
            img_retinex[:, :, i] = ImageProcessor.single_scale_retinex(img_float[:, :, i], sigma)

        for i in range(3):
            mean, std = np.mean(img_retinex[:, :, i]), np.std(img_retinex[:, :, i])
            vmin, vmax = mean - 2.0 * std, mean + 2.0 * std
            img_retinex[:, :, i] = (img_retinex[:, :, i] - vmin) / (vmax - vmin) * 255
        return np.clip(img_retinex, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_msr(img, sigma_list=[15, 80, 250]):
        """Multi Scale Retinex (MSR)"""
        img_float = np.float64(img) + 1.0
        img_retinex = np.zeros_like(img_float)
        for i in range(3):
            for sigma in sigma_list:
                img_retinex[:, :, i] += ImageProcessor.single_scale_retinex(img_float[:, :, i], sigma)
            img_retinex[:, :, i] /= len(sigma_list)

        for i in range(3):
            mean, std = np.mean(img_retinex[:, :, i]), np.std(img_retinex[:, :, i])
            vmin, vmax = mean - 2.0 * std, mean + 2.0 * std
            img_retinex[:, :, i] = (img_retinex[:, :, i] - vmin) / (vmax - vmin) * 255
        return np.clip(img_retinex, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_zero_dce(image_bgr, weights_path='Epoch99.pth'):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DCE_Net().to(device)
        if os.path.exists(weights_path):
            try:
                model.load_state_dict(torch.load(weights_path, map_location=device))
            except:
                pass
        model.eval()
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        data_lowlight = (np.asarray(img_rgb) / 255.0)
        data_lowlight = torch.from_numpy(data_lowlight).float().permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            # Hứng 2 giá trị để không lỗi
            enhanced_image, _ = model(data_lowlight)

        enhanced_image = enhanced_image.squeeze().permute(1, 2, 0).cpu().numpy()
        enhanced_image = np.clip(enhanced_image * 255, 0, 255).astype('uint8')
        return cv2.cvtColor(enhanced_image, cv2.COLOR_RGB2BGR)

    @staticmethod
    def apply_low_light_cnn(image_bgr):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LowLightCNN().to(device)

        # --- LOAD MODEL WEIGHTS ---
        weights_path = 'cnn_model.pth'
        if os.path.exists(weights_path):
            try:
                model.load_state_dict(torch.load(weights_path, map_location=device))
            except:
                print("Lỗi load weight CNN")
        else:
            print("Chưa có file cnn_model.pth, đang chạy với weight ngẫu nhiên!")
        # -------------------------

        model.eval()

        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        data = (np.asarray(img_rgb) / 255.0)
        data = torch.from_numpy(data).float().permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(data)

        output = output.squeeze().permute(1, 2, 0).cpu().numpy()

        if output.max() != output.min():
            output = (output - output.min()) / (output.max() - output.min())

        output = np.clip(output * 255, 0, 255).astype('uint8')
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    @staticmethod
    def calculate_metrics(original, processed):
        if original.shape != processed.shape:
            processed = cv2.resize(processed, (original.shape[1], original.shape[0]))

        mse = np.mean((original - processed) ** 2)
        psnr = 100 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))
        grayA = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        grayB = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        ssim_val = ssim(grayA, grayB, data_range=255)
        entropy_val = shannon_entropy(grayB)
        return round(psnr, 2), round(ssim_val, 4), round(entropy_val, 4)