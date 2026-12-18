import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, font as tkfont
from PIL import Image, ImageTk
import os
import subprocess
import sys
import time


DEFAULT_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space",
]

class NepalSignLanguageDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Nepal Sign Language Detection")
        self.root.configure(bg="#1a1a2e")

        # Initialize variables
        self.model        = None
        self.cap          = None
        self.is_detecting = False
        self.labels       = []
        self.use_test_image = False

        # Setup UI & load resources
        self.setup_ui()
        self.load_labels()
        self.setup_camera()
        self.load_model()

    # ------------------------------------------------------------------
    # Label loading
    # ------------------------------------------------------------------
    def load_labels(self):
        """Load class labels from model/labels.txt"""
        labels_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "labels.txt")
        try:
            with open(labels_path, "r", encoding="utf-8") as f:
                self.labels = [line.strip() for line in f if line.strip()]
            if len(self.labels) != len(DEFAULT_LABELS) or set(self.labels) != set(DEFAULT_LABELS):
                self.labels = DEFAULT_LABELS.copy()
                with open(labels_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(self.labels) + "\n")
            self.status_var.set(f"Labels loaded: {', '.join(self.labels)}")
        except FileNotFoundError:
            self.labels = DEFAULT_LABELS.copy()
            self.status_var.set("Labels unavailable — using standard ASL labels")

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def setup_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame",  background="#1a1a2e")
        style.configure("TLabel",  background="#1a1a2e", foreground="#e0e0e0")
        style.configure("TButton", background="#16213e", foreground="#e0e0e0",
                         padding=8, relief="flat")
        style.map("TButton",
                  background=[("active", "#0f3460")],
                  foreground=[("active", "#ffffff")])

        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # Title
        title_font = tkfont.Font(family="Helvetica", size=18, weight="bold")
        title_label = tk.Label(
            main_frame, text="🤟 Nepal Sign Language Detection",
            font=title_font, bg="#1a1a2e", fg="#e94560"
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))

        # Status
        self.status_var = tk.StringVar(value="Initializing...")
        status_label = tk.Label(
            main_frame, textvariable=self.status_var,
            bg="#1a1a2e", fg="#a0a0c0", font=("Helvetica", 10)
        )
        status_label.grid(row=1, column=0, columnspan=2, pady=3)

        # Video display
        self.video_label = tk.Label(main_frame, bg="#0f3460", bd=2, relief="solid")
        self.video_label.grid(row=2, column=0, columnspan=2, pady=10)

        # Detection result
        self.result_var = tk.StringVar(value="No sign detected")
        result_label = tk.Label(
            main_frame, textvariable=self.result_var,
            font=("Helvetica", 22, "bold"), bg="#1a1a2e", fg="#e94560"
        )
        result_label.grid(row=3, column=0, columnspan=2, pady=8)

        # Confidence bar
        self.confidence_var = tk.StringVar(value="")
        confidence_label = tk.Label(
            main_frame, textvariable=self.confidence_var,
            font=("Helvetica", 12), bg="#1a1a2e", fg="#a0c4ff"
        )
        confidence_label.grid(row=4, column=0, columnspan=2, pady=2)

        # Buttons
        btn_frame = ttk.Frame(main_frame)
        btn_frame.grid(row=5, column=0, columnspan=2, pady=12)

        self.start_button = ttk.Button(btn_frame, text="▶  Start Detection",
                                       command=self.toggle_detection)
        self.start_button.grid(row=0, column=0, padx=8)
        self.start_button.state(["disabled"])

        self.quit_button = ttk.Button(btn_frame, text="✕  Quit", command=self.quit_app)
        self.quit_button.grid(row=0, column=1, padx=8)

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def setup_camera(self):
        for attempt in range(3):
            try:
                if self.cap:
                    self.cap.release()
                self.status_var.set(f"Initializing camera (attempt {attempt+1}/3)...")
                self.root.update()
                self.cap = cv2.VideoCapture(0)
                time.sleep(1)
                if not self.cap.isOpened():
                    raise RuntimeError("Cannot open camera")
                ret, _ = self.cap.read()
                if not ret:
                    raise RuntimeError("Cannot read from camera")
                self.use_test_image = False
                self.status_var.set("✅ Camera ready")
                return
            except Exception as e:
                print(f"Attempt {attempt+1} failed: {e}")
                if attempt < 2:
                    time.sleep(2)
        # Fallback to test image mode
        self.use_test_image = True
        self.status_var.set("⚠ No camera — test image mode active")
        self.start_button.state(["!disabled"])

    def create_test_image(self):
        img = np.ones((480, 640, 3), dtype=np.uint8) * 30
        cv2.putText(img, "TEST MODE (No Camera)", (100, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 200, 120), 2)
        return img

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def load_model(self):
        try:
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "model", "sign_language_model.tflite")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")

            if sys.platform == "darwin":
                raise RuntimeError(
                    "Native TFLite inference is disabled for this macOS/Python build "
                    "because it segfaults in-process. Test mode remains available."
                )
            self.status_var.set("Loading model…")
            self.root.update()

            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys\n"
                        "try:\n"
                        " from ai_edge_litert.interpreter import Interpreter\n"
                        "except Exception:\n"
                        " import tensorflow as tf\n"
                        " Interpreter=tf.lite.Interpreter\n"
                        f"i=Interpreter(model_path={model_path!r}); i.allocate_tensors()\n"
                    ),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if probe.returncode != 0:
                raise RuntimeError(
                    "The TFLite native runtime is incompatible with this Python/macOS "
                    "installation. Test mode remains available."
                )

            try:
                from ai_edge_litert.interpreter import Interpreter
            except Exception:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter

            self.model = Interpreter(model_path=model_path)
            self.model.allocate_tensors()
            self.input_details  = self.model.get_input_details()
            self.output_details = self.model.get_output_details()
            output_shape = self.output_details[0]["shape"]
            if int(output_shape[-1]) != len(self.labels):
                self.model = None
                raise RuntimeError(
                    f"Model output has {int(output_shape[-1])} classes, but "
                    f"{len(self.labels)} labels are loaded"
                )
            self.status_var.set("✅ Model loaded — press Start Detection")
            self.start_button.state(["!disabled"])
        except Exception as e:
            self.status_var.set(f"❌ Model error: {e}")
            print(e)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def preprocess_frame(self, frame):
        img = cv2.resize(frame, (224, 224))
        input_detail = self.input_details[0]
        dtype = input_detail["dtype"]
        if np.issubdtype(dtype, np.floating):
            img = img.astype(dtype) / 255.0
        else:
            quant = input_detail.get("quantization", (0.0, 0))
            scale, zero_point = quant
            img = ((img.astype(np.float32) / 255.0) / scale + zero_point).clip(
                np.iinfo(dtype).min, np.iinfo(dtype).max
            ).astype(dtype)
        img = np.expand_dims(img, axis=0)
        return img

    def predict_sign(self, frame):
        if self.model is None or not self.labels:
            return "—", 0.0
        try:
            processed = self.preprocess_frame(frame)
            self.model.set_tensor(self.input_details[0]["index"], processed)
            self.model.invoke()
            prediction = self.model.get_tensor(self.output_details[0]["index"])[0]
            output_detail = self.output_details[0]
            if np.issubdtype(prediction.dtype, np.integer):
                scale, zero_point = output_detail.get("quantization", (0.0, 0))
                prediction = (prediction.astype(np.float32) - zero_point) * scale
            idx        = int(np.argmax(prediction))
            confidence = float(prediction[idx])
            label      = self.labels[idx] if idx < len(self.labels) else f"Class {idx}"
            return label, confidence
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Error", 0.0

    # ------------------------------------------------------------------
    # Frame update loop
    # ------------------------------------------------------------------
    def update_frame(self):
        if not self.is_detecting:
            return

        if self.use_test_image:
            frame, ret = self.create_test_image(), True
        else:
            ret, frame = self.cap.read()

        if ret:
            frame = cv2.flip(frame, 1)

            # Draw ROI rectangle (hand region)
            h, w = frame.shape[:2]
            roi_x1, roi_y1 = w // 4, h // 8
            roi_x2, roi_y2 = 3 * w // 4, 7 * h // 8
            cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (233, 69, 96), 2)
            cv2.putText(frame, "Place hand here", (roi_x1, roi_y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (233, 69, 96), 1)

            # Predict on ROI crop
            roi_crop       = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            label, conf    = self.predict_sign(roi_crop)

            self.result_var.set(f"Sign: {label}")
            self.confidence_var.set(f"Confidence: {conf * 100:.1f}%")

            # Display
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img       = ImageTk.PhotoImage(Image.fromarray(rgb_frame))
            self.video_label.configure(image=img)
            self.video_label.image = img

        self.root.after(15, self.update_frame)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------
    def toggle_detection(self):
        if not self.is_detecting:
            if not self.use_test_image and (self.cap is None or not self.cap.isOpened()):
                self.setup_camera()
            if self.model is not None:
                self.is_detecting = True
                self.start_button.configure(text="⏹  Stop Detection")
                self.update_frame()
        else:
            self.is_detecting = False
            self.start_button.configure(text="▶  Start Detection")
            self.result_var.set("No sign detected")
            self.confidence_var.set("")

    def quit_app(self):
        self.is_detecting = False
        if self.cap:
            self.cap.release()
        self.root.quit()


def main():
    root = tk.Tk()
    root.resizable(False, False)
    app = NepalSignLanguageDetector(root)
    root.protocol("WM_DELETE_WINDOW", app.quit_app)
    root.mainloop()


if __name__ == "__main__":
    main()