# Emotion Capture 🧠

**Emotion Capture** is a real-time facial expression recognition system that leverages Computer Vision and Deep Learning (PyTorch) to identify human emotions from facial expressions. The system detects faces using OpenCV and classifies emotions such as **Happy, Sad, Angry, Fear, Surprise, Disgust, and Contempt** using an **EfficientNet-B0** transfer learning model.

The application is served via an interactive, premium-designed Streamlit dashboard that supports live camera capture, dataset exploration, and interactive model training.

---

## ✨ Features

1. **📷 Real-Time Inference**:
   - Take snapshots using your webcam or upload image files (`PNG`, `JPG`, `JPEG`).
   - Detects multiple faces in a single frame using optimized OpenCV Haar Cascade settings.
   - Draws glowing glassmorphic bounding boxes showing predictions and confidence scores.
   - Displays full probability breakdown progress bars for each detected face.

2. **📈 Model Training Dashboard**:
   - Fine-tune the pre-trained EfficientNet-B0 neural network directly from the web browser.
   - Select hyperparameters (Epochs, Batch Size, Learning Rate) dynamically.
   - Displays real-time training progress, dynamic loss/accuracy curves, classification report, and Seaborn confusion matrix heatmaps upon completion.

3. **📊 Dataset Insights**:
   - Displays dataset statistics and class distribution charts.
   - View random grids of 48x48 sample images from the dataset folders dynamically for each selected emotion.

---

## ⚙️ Model Architecture & Tuning

* **Backbone**: `EfficientNet-B0` pre-trained on ImageNet.
* **Resolution**: Input resized to `128x128` (RGB) to minimize pixels and optimize CPU backpropagation. This enables super-fast training speeds (~30s per epoch) on standard machines.
* **Training Method**: Full network fine-tuning (unfrozen feature extraction weights + custom classifier head optimized with `Adam` at learning rate `2e-4`).
* **Performance**: Achieved **98.47% validation accuracy** and a validation loss of **0.0357** within 15 epochs!

---

## 📁 Project Structure

```
├── app.py              # Main Streamlit UI application
├── model.py            # Dataset loading, model architecture, and PyTorch training loop
├── utils.py            # OpenCV face detection and visualizer utilities
├── dataset/            # Training dataset grouped by emotion folders
│   ├── anger/
│   ├── contempt/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sadness/
│   └── surprise/
├── emotion_model.pth   # Saved fine-tuned model weights
├── .gitignore          # Ignores temp files, caches, and IDE folders
└── README.md           # Project documentation
```

---

## 🛠️ Setup & Execution

### 1. Prerequisites
Ensure you have Python 3.8+ installed (tested on Python 3.13).

### 2. Install Dependencies
Install the required packages using `pip`:
```bash
pip install opencv-python<5 timm torch torchvision streamlit scikit-learn matplotlib seaborn pillow pandas numpy
```
*Note: Make sure to install `opencv-python` version 4.x (using `"opencv-python<5"`) to restore compatibility with Haar Cascade APIs.*

### 3. Run the App
Start the Streamlit application server:
```bash
streamlit run app.py
```

The application will launch on your local host (defaults to `http://localhost:8501`).
