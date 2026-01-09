import cv2
import numpy as np
import torch
import math
import os
from skimage.metrics import structural_similarity as ssim
from skimage.measure import shannon_entropy
from model import DCE_Net, LowLightCNN


class ImageProcessorOpt:
    # --- CACHE MODEL (Singleton Pattern) ---
    _dce_model = None
    _cnn_model = None
    _device = None

    @classmethod
    def get_device(cls):
        if cls._device is None:
            cls._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return cls._device

    @staticmethod
    def resize_image(image, max_width=800):
        h, w = image.shape[:2]
        if w > max_width:
            scale = max_width / w
            new_h = int(h * scale)
            return cv2.resize(image, (max_width, new_h), interpolation=cv2.INTER_AREA)
        return image

    @staticmethod
    def calculate_metrics(original, processed):
        # Resize về cùng kích thước để so sánh
        if original.shape != processed.shape:
            processed = cv2.resize(processed, (original.shape[1], original.shape[0]))

        # Tính PSNR nhanh hơn bằng numpy thuần
        mse = np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)
        psnr = 100 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))

        # SSIM và Entropy tốn thời gian, chỉ tính trên kênh Gray
        grayA = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        grayB = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        ssim_val = ssim(grayA, grayB, data_range=255)
        entropy_val = shannon_entropy(grayB)

        return round(psnr, 2), round(ssim_val, 4), round(entropy_val, 4)

    # --- CÁC THUẬT TOÁN CƠ BẢN (Dùng OpenCV C++ bind cực nhanh) ---
    @staticmethod
    def apply_grayscale(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.merge([gray, gray, gray])

    @staticmethod
    def apply_gaussian_blur(image, ksize=3):
        return cv2.GaussianBlur(image, (ksize | 1, ksize | 1), 0)

    @staticmethod
    def apply_median_filter(image, ksize=3):
        return cv2.medianBlur(image, ksize | 1)

    @staticmethod
    def apply_he(image):
        # Tách kênh YUV, chỉ equalize kênh Y (độ sáng)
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
    def apply_ssr(img, sigma=80):
        # Vectorization hoàn toàn (Nhanh hơn 5x so với loop)
        # Chuyển sang float một lần
        img_float = img.astype(np.float32) + 1.0
        blur = cv2.GaussianBlur(img_float, (0, 0), sigma)
        retinex = np.log(img_float) - np.log(blur)  # Dùng log tự nhiên (ln) nhanh hơn log10

        # Normalize vector
        retinex_mean = np.mean(retinex, axis=(0, 1), keepdims=True)
        retinex_std = np.std(retinex, axis=(0, 1), keepdims=True)

        vmin = retinex_mean - 2.0 * retinex_std
        vmax = retinex_mean + 2.0 * retinex_std

        retinex = (retinex - vmin) / (vmax - vmin + 1e-6) * 255
        return np.clip(retinex, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_msr(img, sigma_list=[15, 80, 250]):
        img_float = img.astype(np.float32) + 1.0
        retinex = np.zeros_like(img_float)

        # Tính tổng log
        for sigma in sigma_list:
            blur = cv2.GaussianBlur(img_float, (0, 0), sigma)
            retinex += (np.log(img_float) - np.log(blur))

        retinex /= len(sigma_list)

        # Normalize vector
        mean = np.mean(retinex, axis=(0, 1), keepdims=True)
        std = np.std(retinex, axis=(0, 1), keepdims=True)
        vmin, vmax = mean - 2.0 * std, mean + 2.0 * std

        retinex = (retinex - vmin) / (vmax - vmin + 1e-6) * 255
        return np.clip(retinex, 0, 255).astype(np.uint8)

    # --- DEEP LEARNING (Đã tối ưu Cache Model) ---
    @classmethod
    def apply_zero_dce(cls, image_bgr, weights_path='Epoch99.pth'):
        device = cls.get_device()

        # Chỉ load model MỘT LẦN duy nhất
        if cls._dce_model is None:
            if not os.path.exists(weights_path):
                return image_bgr
            print(f"🔄 [V2] Đang load model Zero-DCE vào {device}...")
            model = DCE_Net().to(device)
            try:
                model.load_state_dict(torch.load(weights_path, map_location=device))
                model.eval()
                cls._dce_model = model
            except Exception as e:
                print(f"Lỗi load Zero-DCE: {e}")
                return image_bgr

        # Resize nhỏ để suy luận nhanh (Inference), sau đó resize kết quả về gốc
        # Zero-DCE ước lượng đường cong, nên có thể chạy ở độ phân giải thấp
        h_org, w_org = image_bgr.shape[:2]

        # Scale down input if too big to speed up GPU/CPU
        scale_factor = 1.0
        if w_org > 512:  # Giới hạn size input vào mạng
            scale_factor = 512 / w_org
            img_small = cv2.resize(image_bgr, (0, 0), fx=scale_factor, fy=scale_factor)
        else:
            img_small = image_bgr

        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)
        data_lowlight = (np.asarray(img_rgb) / 255.0)
        data_lowlight = torch.from_numpy(data_lowlight).float().permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            enhanced_image, _ = cls._dce_model(data_lowlight)

        enhanced_image = enhanced_image.squeeze().permute(1, 2, 0).cpu().numpy()
        enhanced_image = np.clip(enhanced_image * 255, 0, 255).astype('uint8')
        enhanced_bgr = cv2.cvtColor(enhanced_image, cv2.COLOR_RGB2BGR)

        # Resize lại về kích thước gốc nếu đã thu nhỏ
        if scale_factor != 1.0:
            enhanced_bgr = cv2.resize(enhanced_bgr, (w_org, h_org))

        return enhanced_bgr

    @classmethod
    def apply_low_light_cnn(cls, image_bgr):
        device = cls.get_device()
        weights_path = 'cnn_model.pth'

        # Singleton Loading
        if cls._cnn_model is None:
            if not os.path.exists(weights_path):
                return image_bgr
            print(f"🔄 [V2] Đang load model CNN vào {device}...")
            model = LowLightCNN().to(device)
            try:
                model.load_state_dict(torch.load(weights_path, map_location=device))
                model.eval()
                cls._cnn_model = model
            except:
                return image_bgr

        # Resize input xuống cố định để tăng tốc độ
        h, w = image_bgr.shape[:2]
        input_size = 256  # CNN này train ở size nhỏ, nên inference size nhỏ sẽ tốt và nhanh
        img_resized = cv2.resize(image_bgr, (input_size, input_size))

        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        data = (np.asarray(img_rgb) / 255.0)
        data = torch.from_numpy(data).float().permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            output = cls._cnn_model(data)

        output = output.squeeze().permute(1, 2, 0).cpu().numpy()
        output = np.clip(output * 255, 0, 255).astype('uint8')
        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        # Resize output về kích thước gốc
        return cv2.resize(output_bgr, (w, h))