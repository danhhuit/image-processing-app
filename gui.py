import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from PIL import Image, ImageTk
import cv2
import time
import numpy as np
import os
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# IMPORT CẢ 3 PHIÊN BẢN PROCESSOR
from processor import ImageProcessor as ProcV1
from processor_v2 import ImageProcessorOpt as ProcV2
from processor_v3 import ImageProcessorUpgrade as ProcV3


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Phần Mềm Xử Lý Ảnh Thiếu Sáng - Đa Phiên Bản")
        self.root.geometry("1350x900")

        self.original_full_image = None
        self.processing_image = None
        self.processed_results = {}
        self.metrics_results = {}

        self.style = ttk.Style()
        self.style.configure('.', font=('Helvetica', 10))
        self._init_ui()

    def _init_ui(self):
        self.sidebar = ttk.Frame(self.root, width=340, padding=20, bootstyle="light")
        self.sidebar.pack(side=LEFT, fill=Y)
        self.sidebar.pack_propagate(False)

        ttk.Label(self.sidebar, text="BẢNG ĐIỀU KHIỂN", font=("Helvetica", 16, "bold"), bootstyle="inverse-light").pack(
            pady=(0, 10), fill=X)

        # --- KHU VỰC CHỌN PHIÊN BẢN ---
        frame_ver = ttk.Labelframe(self.sidebar, text="Phiên Bản Hệ Thống", padding=10, bootstyle="primary")
        frame_ver.pack(fill=X, pady=(0, 15))

        self.ver_var = tk.StringVar(value="V1")
        self.combo_ver = ttk.Combobox(frame_ver, textvariable=self.ver_var, state="readonly",
                                      font=("Helvetica", 10, "bold"))
        self.combo_ver['values'] = ["V1: Bản Gốc (Original)", "V2: Bản Tối Ưu (Optimized)",
                                    "V3: Bản Nâng Cấp (Upgraded)"]
        self.combo_ver.current(0)
        self.combo_ver.pack(fill=X)
        self.combo_ver.bind("<<ComboboxSelected>>", lambda e: self.reset_app())
        # --------------------------------

        self.btn_load = ttk.Button(self.sidebar, text=" 📂  Chọn Ảnh", bootstyle=PRIMARY, command=self.load_image)
        self.btn_load.pack(fill=X, pady=5)

        self.btn_cam = ttk.Button(self.sidebar, text=" 📸  Webcam", bootstyle=INFO, command=self.capture_webcam)
        self.btn_cam.pack(fill=X, pady=5)

        self.btn_reset = ttk.Button(self.sidebar, text=" 🔄  Làm Mới", bootstyle=DANGER, command=self.reset_app)
        self.btn_reset.pack(fill=X, pady=(5, 15))

        ttk.Separator(self.sidebar).pack(fill=X, pady=15)

        # Controls Params
        frame_blur = ttk.Frame(self.sidebar, bootstyle="light")
        frame_blur.pack(fill=X)
        ttk.Label(frame_blur, text="Blur Size:", bootstyle="inverse-light").pack(side=LEFT)
        self.lbl_blur_val = ttk.Label(frame_blur, text="3", bootstyle="inverse-light", font=("Helvetica", 10, "bold"))
        self.lbl_blur_val.pack(side=RIGHT)
        self.blur_var = tk.IntVar(value=3)
        self.scale_blur = ttk.Scale(self.sidebar, from_=1, to=15, orient=HORIZONTAL, variable=self.blur_var,
                                    command=self.update_blur_label, bootstyle=SECONDARY)
        self.scale_blur.pack(fill=X, pady=(0, 15))

        frame_clahe = ttk.Frame(self.sidebar, bootstyle="light")
        frame_clahe.pack(fill=X)
        ttk.Label(frame_clahe, text="CLAHE Limit:", bootstyle="inverse-light").pack(side=LEFT)
        self.lbl_clahe_val = ttk.Label(frame_clahe, text="2.0", bootstyle="inverse-light",
                                       font=("Helvetica", 10, "bold"))
        self.lbl_clahe_val.pack(side=RIGHT)
        self.clahe_var = tk.DoubleVar(value=2.0)
        self.scale_clahe = ttk.Scale(self.sidebar, from_=0.5, to=10.0, orient=HORIZONTAL, variable=self.clahe_var,
                                     command=self.update_clahe_label, bootstyle=SECONDARY)
        self.scale_clahe.pack(fill=X, pady=(0, 15))

        ttk.Separator(self.sidebar).pack(fill=X, pady=15)

        self.btn_process = ttk.Button(self.sidebar, text="⚡ BẮT ĐẦU XỬ LÝ", bootstyle=(SUCCESS, "outline"),
                                      state="disabled", command=self.start_processing_thread)
        self.btn_process.pack(fill=X, pady=10, ipady=5)

        self.btn_chart = ttk.Button(self.sidebar, text="📊 Xem Biểu Đồ So Sánh", bootstyle=WARNING, state="disabled",
                                    command=self.show_comparison_charts)
        self.btn_chart.pack(fill=X, pady=5)

        self.btn_save = ttk.Button(self.sidebar, text="💾 Lưu Kết Quả", bootstyle=DARK, state="disabled",
                                   command=self.save_results)
        self.btn_save.pack(fill=X, pady=5)

        self.lbl_status = ttk.Label(self.sidebar, text="Vui lòng chọn ảnh.", bootstyle="secondary", wraplength=300)
        self.lbl_status.pack(side=BOTTOM, pady=20)
        self.progress = ttk.Progressbar(self.sidebar, mode='indeterminate', bootstyle="success-striped")

        # Main Area
        self.main_area = ttk.Frame(self.root, padding=20)
        self.main_area.pack(side=RIGHT, fill=BOTH, expand=True)

        self.frame_images = ttk.Labelframe(self.main_area, text=" Khu Vực Hiển Thị ", padding=15)
        self.frame_images.pack(expand=True, fill=BOTH)

        f_left = ttk.Frame(self.frame_images)
        f_left.pack(side=LEFT, expand=True, fill=BOTH, padx=10)
        ttk.Label(f_left, text="ẢNH GỐC", font=("Helvetica", 12, "bold")).pack(pady=(0, 10))
        img_container_l = ttk.Frame(f_left, bootstyle="secondary", padding=2)
        img_container_l.pack(expand=True, fill=BOTH)
        self.lbl_img_org = ttk.Label(img_container_l, text="Trống", anchor="center", background="#e9ecef")
        self.lbl_img_org.pack(expand=True, fill=BOTH)

        f_right = ttk.Frame(self.frame_images)
        f_right.pack(side=RIGHT, expand=True, fill=BOTH, padx=10)
        ttk.Label(f_right, text="KẾT QUẢ XỬ LÝ", font=("Helvetica", 12, "bold")).pack(pady=(0, 10))
        self.combo_res = ttk.Combobox(f_right, state="readonly", font=("Helvetica", 10))
        self.combo_res.set("Chọn phương pháp...")
        self.combo_res.bind("<<ComboboxSelected>>", self.update_display_result)
        self.combo_res.pack(fill=X, pady=(0, 10))
        img_container_r = ttk.Frame(f_right, bootstyle="secondary", padding=2)
        img_container_r.pack(expand=True, fill=BOTH)
        self.lbl_img_res = ttk.Label(img_container_r, text="Trống", anchor="center", background="#e9ecef")
        self.lbl_img_res.pack(expand=True, fill=BOTH)
        self.lbl_metrics = ttk.Label(f_right, text="", bootstyle="info", font=("Helvetica", 11, "bold"))
        self.lbl_metrics.pack(pady=15)

    def toggle_inputs(self, state="normal"):
        self.btn_load.config(state=state)
        self.btn_cam.config(state=state)
        self.btn_reset.config(state=state)
        self.scale_blur.config(state=state)
        self.scale_clahe.config(state=state)
        self.btn_process.config(state=state)
        self.combo_ver.config(state="readonly" if state == "normal" else "disabled")
        if state == "disabled":
            self.btn_save.config(state="disabled")
            self.btn_chart.config(state="disabled")

    def update_blur_label(self, value):
        val = int(float(value))
        if val % 2 == 0: val += 1
        self.lbl_blur_val.config(text=str(val))
        self.blur_var.set(val)

    def update_clahe_label(self, value):
        self.lbl_clahe_val.config(text=f"{float(value):.1f}")

    def reset_app(self):
        self.original_full_image = None
        self.processing_image = None
        self.processed_results = {}
        self.metrics_results = {}
        self.lbl_img_org.config(image='', text="Trống")
        self.lbl_img_res.config(image='', text="Trống")
        self.blur_var.set(3)
        self.update_blur_label(3)
        self.clahe_var.set(2.0)
        self.update_clahe_label(2.0)
        self.combo_res.set('Chọn phương pháp...')
        self.combo_res['values'] = []
        self.lbl_metrics.config(text="")
        version = self.combo_ver.get().split(":")[0]
        self.lbl_status.config(text=f"[{version}] Đã làm mới. Vui lòng chọn ảnh.")
        self.btn_process.config(state="disabled")
        self.btn_chart.config(state="disabled")
        self.btn_save.config(state="disabled")

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image", "*.jpg;*.png;*.jpeg")])
        if path:
            stream = open(path, "rb")
            bytes = bytearray(stream.read())
            np_arr = np.asarray(bytes, dtype=np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            if img is not None:
                self.reset_app()
                self.original_full_image = img
                self.processing_image = ProcV2.resize_image(img, max_width=800)  # Dùng hàm V2 resize cho nhanh
                self.show_image(self.processing_image, self.lbl_img_org)
                self.lbl_status.config(text=f"Đã tải: {os.path.basename(path)}")
                self.btn_process.config(state="normal")

    def capture_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Lỗi", "Không mở được Webcam")
            return
        messagebox.showinfo("Webcam", "Nhấn SPACE để chụp, ESC để hủy")
        while True:
            ret, frame = cap.read()
            if not ret: break
            cv2.imshow("Webcam", frame)
            k = cv2.waitKey(1)
            if k == 32:
                self.reset_app()
                self.original_full_image = frame
                self.processing_image = ProcV2.resize_image(frame, max_width=800)
                self.show_image(self.processing_image, self.lbl_img_org)
                self.lbl_status.config(text="Đã chụp từ Webcam")
                self.btn_process.config(state="normal")
                cv2.destroyAllWindows()
                break
            elif k == 27:
                cv2.destroyAllWindows()
                break
        cap.release()

    def show_image(self, cv_img, label):
        h, w = cv_img.shape[:2]
        img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        MAX_DISPLAY_W = 500
        MAX_DISPLAY_H = 550
        scale = min(MAX_DISPLAY_W / w, MAX_DISPLAY_H / h)
        new_w, new_h = int(w * scale), int(h * scale)
        if new_w <= 0 or new_h <= 0: return
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        label.config(image=tk_img, text="")
        label.image = tk_img

    def start_processing_thread(self):
        self.toggle_inputs("disabled")
        self.progress.pack(side=BOTTOM, fill=X, padx=10, pady=10)
        self.progress.start(15)

        ver = self.combo_ver.get()
        self.lbl_status.config(text=f"⏳ [{ver}] Đang xử lý... Vui lòng đợi.")
        threading.Thread(target=self.run_logic, daemon=True).start()

    def run_logic(self):
        try:
            start_time = time.time()
            img = self.processing_image.copy()
            blur = self.blur_var.get()
            clip = self.clahe_var.get()

            # Lấy phiên bản đang chọn
            ver_text = self.combo_ver.get()
            res = {}

            # --- LOGIC CHO BẢN GỐC (V1) ---
            if "V1" in ver_text:
                res['Grayscale (Gốc)'] = ProcV1.apply_grayscale(img)
                res['Gaussian Blur'] = ProcV1.apply_gaussian_blur(img, blur)
                res['Median Filter'] = ProcV1.apply_median_filter(img, blur)
                res['Histogram Equalization'] = ProcV1.apply_he(img)
                res['CLAHE'] = ProcV1.apply_clahe(img, clip)
                res['Homomorphic'] = ProcV1.homomorphic_filter(img)
                res['Retinex SSR'] = ProcV1.apply_ssr(img, sigma=80)
                res['Retinex MSR'] = ProcV1.apply_msr(img)
                res['Zero-DCE'] = ProcV1.apply_zero_dce(img, 'Epoch99.pth')
                res['Low-Light CNN'] = ProcV1.apply_low_light_cnn(img)

            # --- LOGIC CHO BẢN TỐI ƯU (V2) ---
            elif "V2" in ver_text:
                res['Grayscale (Tối ưu)'] = ProcV2.apply_grayscale(img)
                res['Gaussian Blur'] = ProcV2.apply_gaussian_blur(img, blur)
                res['Median Filter'] = ProcV2.apply_median_filter(img, blur)
                res['Histogram Eq'] = ProcV2.apply_he(img)
                res['CLAHE (Fast)'] = ProcV2.apply_clahe(img, clip)
                res['Retinex SSR (Vectorized)'] = ProcV2.apply_ssr(img, sigma=80)
                res['Retinex MSR (Vectorized)'] = ProcV2.apply_msr(img)
                res['Zero-DCE'] = ProcV2.apply_zero_dce(img, 'Epoch99.pth')
                res['Low-Light CNN (Safe)'] = ProcV2.apply_low_light_cnn(img)

            # --- LOGIC CHO BẢN NÂNG CẤP (V3) ---
            elif "V3" in ver_text:
                res['Gamma Correction (New)'] = ProcV3.apply_gamma_correction(img, gamma=0.5)
                res['CLAHE LAB Color (New)'] = ProcV3.apply_clahe_lab(img, clip)
                res['Retinex MSRCR (Color Restore)'] = ProcV3.apply_msrcr(img)
                res['Fusion (Gamma + CLAHE)'] = ProcV3.apply_fusion(img)
                # Dùng ké V2 các phương pháp cơ bản để so sánh
                res['Grayscale'] = ProcV2.apply_grayscale(img)
                res['Zero-DCE'] = ProcV2.apply_zero_dce(img, 'Epoch99.pth')

            self.processed_results = res
            self.metrics_results = {}

            # Tính chỉ số (Dùng hàm metrics tối ưu của V2 cho nhanh)
            for k, v in res.items():
                self.metrics_results[k] = ProcV2.calculate_metrics(img, v)
            end_time = time.time()  # Lấy thời gian kết thúc
            elapsed_time = end_time - start_time  # Tính khoảng lệch

            # QUAN TRỌNG: Dùng lambda để truyền biến elapsed_time vào
            self.root.after(0, lambda: self.done_logic(elapsed_time))
            # ----------------------

        except Exception as e:
            print(e)
            # Sửa cả chỗ báo lỗi này cho an toàn (truyền 0 vào nếu lỗi)
            self.root.after(0, lambda: messagebox.showerror("Lỗi", str(e)))
            self.root.after(0, self.stop_progress)
    def done_logic(self,elapsed_time):
        self.stop_progress()
        self.lbl_status.config(text=f"✅ Hoàn tất! Tổng thời gian: {elapsed_time:.2f} giây")  # <--- [SỬA]

        self.toggle_inputs("normal")
        self.btn_save.config(state="normal")
        self.btn_chart.config(state="normal")
        keys = list(self.processed_results.keys())
        self.combo_res['values'] = keys
        if keys: self.combo_res.current(0)
        self.update_display_result()
        messagebox.showinfo("Thành công", f"Đã chạy xong {self.combo_ver.get()}!")

    def stop_progress(self):
        self.progress.stop()
        self.progress.pack_forget()

    def update_display_result(self, event=None):
        key = self.combo_res.get()
        if key in self.processed_results:
            self.show_image(self.processed_results[key], self.lbl_img_res)
            m = self.metrics_results[key]
            self.lbl_metrics.config(text=f"PSNR: {m[0]} dB   |   SSIM: {m[1]}   |   Entropy: {m[2]}")

    def show_comparison_charts(self):
        if not self.metrics_results: return

        # Tạo cửa sổ mới
        chart_window = ttk.Toplevel(self.root)
        chart_window.title("Biểu Đồ So Sánh Hiệu Suất")
        chart_window.geometry("1200x950")  # Tăng chiều cao cửa sổ

        methods = list(self.metrics_results.keys())

        # Rút gọn tên hiển thị để đỡ bị tràn
        short_names = []
        for m in methods:
            name = m.split('(')[0].strip()
            name = name.replace("Histogram Equalization", "HE") \
                .replace("Gaussian Blur", "G-Blur") \
                .replace("Median Filter", "Median") \
                .replace("Retinex", "") \
                .replace("Correction", "")
            short_names.append(name)

        psnrs = [self.metrics_results[m][0] for m in methods]
        ssims = [self.metrics_results[m][1] for m in methods]
        entropies = [self.metrics_results[m][2] for m in methods]

        plt.style.use('ggplot')

        # FIX LỖI: Tăng chiều cao (figsize) và dùng constrained_layout để tự động chống đè
        fig, axes = plt.subplots(3, 1, figsize=(10, 14), constrained_layout=True)

        # Biểu đồ 1: PSNR
        bars1 = axes[0].bar(short_names, psnrs, color='#3498db')
        axes[0].set_title('PSNR (dB) - Cao là tốt', fontsize=12, pad=10)
        axes[0].set_ylabel("Giá trị")
        axes[0].tick_params(axis='x', rotation=20, labelsize=9)  # Xoay chữ 20 độ

        # Thêm số liệu lên đầu cột
        for bar in bars1:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, height,
                         f'{height}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Biểu đồ 2: SSIM
        bars2 = axes[1].bar(short_names, ssims, color='#2ecc71')
        axes[1].set_title('SSIM - Gần 1.0 là tốt', fontsize=12, pad=10)
        axes[1].set_ylabel("Giá trị")
        axes[1].set_ylim(0, 1.1)  # Giới hạn trục Y của SSIM
        axes[1].tick_params(axis='x', rotation=20, labelsize=9)  # Xoay chữ

        for bar in bars2:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, height,
                         f'{height}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Biểu đồ 3: Entropy
        bars3 = axes[2].bar(short_names, entropies, color='#e74c3c')
        axes[2].set_title('Entropy - Cao là nhiều chi tiết', fontsize=12, pad=10)
        axes[2].set_ylabel("Giá trị")
        axes[2].tick_params(axis='x', rotation=20, labelsize=9)  # Xoay chữ

        for bar in bars3:
            height = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, height,
                         f'{height}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Vẽ lên giao diện Tkinter
        canvas = FigureCanvasTkAgg(fig, master=chart_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=10, pady=10)

    def save_results(self):
        folder = filedialog.askdirectory()
        if folder:
            for k, v in self.processed_results.items():
                name = k.replace(" ", "_").replace("(", "").replace(")", "") + ".jpg"
                cv2.imwrite(os.path.join(folder, name), v)
            report_path = os.path.join(folder, "Bao_cao_chi_so.txt")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(f"{'Method':<30} | {'PSNR':<10} | {'SSIM':<10} | {'Entropy':<10}\n")
                f.write("-" * 70 + "\n")
                for k, v in self.metrics_results.items():
                    f.write(f"{k:<30} | {v[0]:<10} | {v[1]:<10} | {v[2]:<10}\n")
            messagebox.showinfo("Đã lưu", f"Lưu ảnh và báo cáo tại:\n{folder}")