# Nepal Sign Language Detection 🤟

A real-time **Sign Language Detection** desktop application built for **Nepal**, using **MobileNetV2** transfer learning, **TensorFlow Lite**, **OpenCV**, and **Tkinter**.

---

## 📸 Demo

> Real-time sign detection through webcam with a Region of Interest (ROI) guide and confidence score.

---

## 🗂 Project Structure

```
SLD/
├── asl_alphabet_train/   # Training dataset (not included in repo)
├── asl_alphabet_test/    # Testing dataset (not included in repo)
├── model/
│   ├── sign_language_model.tflite   # Trained TFLite model
│   └── labels.txt                   # Class label names
├── logs/                # TensorBoard training logs
├── main.py              # Real-time detection application
├── model.py             # Model training script
└── requirements.txt     # Python dependencies
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/XJabin/Nepal-Sign-Language-Detection.git
cd Nepal-Sign-Language-Detection
```

### 2. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, grant the Terminal or IDE permission to use the camera in
**System Settings → Privacy & Security → Camera**.

### 3. Run the application

```bash
python main.py
```

> ✅ The app will load the pre-trained model from `model/sign_language_model.tflite` and start the camera for real-time detection.

---

## 🧠 Train Your Own Model

If you have a dataset of sign language images in `asl_alphabet_train/` (organized by class subfolder), run:

```bash
python model.py
```

This will:
- Load and normalize the dataset
- Fine-tune MobileNetV2 on your data
- Save the trained model as `model/sign_language_model.tflite`
- Save class labels to `model/labels.txt`

---

## 🖥 How It Works

| Component | Technology |
|-----------|-----------|
| Model Architecture | MobileNetV2 (Transfer Learning) |
| Inference | TensorFlow Lite |
| Camera Feed | OpenCV |
| UI | Tkinter (dark theme) |
| Platform | Windows / Linux / macOS |

The detector crops a **Region of Interest** from the camera feed, runs TFLite inference, and displays the predicted sign with a confidence score.

---

## 📦 Dataset

This project was trained on the [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) from Kaggle. You can adapt it for Nepali Sign Language by replacing the dataset folders.

### Training and held-out evaluation

Place exactly 29 class subdirectories in both `asl_alphabet_train/` and
`asl_alphabet_test/`. Training will stop with an error if the class sets differ
or if the dataset is detected as fewer than 29 classes.

```bash
python model.py
```

After training, held-out metrics are written to
`model/test_results.json`, including loss, accuracy, per-class precision/recall/F1,
and the confusion matrix. The public copies are
`results/results.json` and `results/confusion_matrix.json`.

### Model status

The previous TFLite artifact has been removed because it was trained on only one
class and could not safely represent the 29 expected classes. No accuracy is
claimed until a held-out 29-class test run completes and produces
`results/results.json`.

---

## 📄 License

MIT License © 2025 [XJabin](https://github.com/XJabin)

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.
