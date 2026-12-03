# 🌿 Leaf Disease Classification Using Deep Learning

A deep learning-based plant leaf disease classification system that compares a **Custom Convolutional Neural Network (CNN)** with **MobileNetV2 Transfer Learning** and provides an interactive prediction interface using Streamlit.

## 📌 Project Overview

This project classifies plant leaf images into 38 categories covering healthy leaves and different plant diseases.

Two deep learning approaches were implemented and evaluated using the PlantVillage dataset:

1. Custom CNN trained from scratch.
2. MobileNetV2 using pretrained ImageNet weights and transfer learning.

A Streamlit web application allows users to upload leaf images and receive predicted disease categories with confidence scores.

## 🎯 Objectives

- Analyze and preprocess the PlantVillage dataset.
- Build a custom CNN architecture for image classification.
- Apply transfer learning using MobileNetV2.
- Evaluate both models using classification metrics.
- Compare model accuracy, precision, recall, F1-score, training time, and inference time.
- Deploy the selected model through an interactive Streamlit application.

## 📊 Dataset

**Dataset:** PlantVillage

| Dataset split | Images |
|---|---:|
| Training | 39,348 |
| Validation | 4,248 |
| Testing | 10,709 |
| **Total** | **54,305** |

- Number of classes: 38
- Image dimensions: 224 × 224
- Image format: RGB

The dataset contains healthy and diseased leaf images from multiple plant species. The dataset is imbalanced, with varying image counts across classes.

The dataset images are not included in this repository.

## 🧠 Models Implemented

### 1. Custom CNN

A convolutional neural network developed and trained from scratch.

Main components:
- Convolutional layers
- Batch normalization
- Max pooling
- Data augmentation
- Global average pooling
- Dense layers
- Dropout
- Softmax output layer

Class weighting and early stopping were used during training.

### 2. MobileNetV2 Transfer Learning

MobileNetV2 pretrained on ImageNet was used as a feature extractor.

Architecture:
- Pretrained MobileNetV2 backbone
- Frozen convolutional base
- Global average pooling
- Dense layer with 256 neurons
- Dropout
- Softmax classifier with 38 output classes

The pretrained backbone was frozen during feature extraction, and a classifier head was trained on the PlantVillage dataset.

## 📈 Model Performance Comparison

Both models were evaluated on the same test set containing 10,709 images.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 84.34% | **96.13%** |
| Macro Precision | 83.55% | **94.81%** |
| Macro Recall | 85.32% | **95.49%** |
| Macro F1-score | 82.70% | **95.08%** |
| Training time (minutes) | 811.72 | 37.35 |
| Inference time (ms/image) | **11.29** | 17.18 |

### Key Findings

- MobileNetV2 achieved the highest classification accuracy of 96.13%.
- MobileNetV2 achieved a macro F1-score of 95.08%.
- The Custom CNN had lower measured inference latency.
- MobileNetV2 provided the best overall classification performance.

**Timing note:** The MobileNetV2 pipeline time includes feature extraction and classifier training, while the Custom CNN training time represents its model training stage. These training-time measurements are not strictly equivalent.

## 🖥️ Streamlit Application

The application provides:

- Leaf image upload.
- Image preview.
- Disease classification using MobileNetV2.
- Prediction confidence.
- Top 3 predicted classes.
- Healthy/disease category indication.

### Example Prediction

**Predicted class:** Apple – Cedar apple rust

**Confidence:** 78.71%

The application uses the saved MobileNetV2 model and its integrated input preprocessing.

## 🛠️ Technology Stack

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- Streamlit

## 📁 Project Structure

```text
Leaf-Disease-Classification/
│
├── app.py
├── analyze_dataset.py
├── compare_models.py
├── download_dataset.py
├── train_cnn.py
├── train_mobilenet.py
├── .gitignore
│
├── data/
│   └── processed/
│       └── class_names.json
│
├── models/
│   ├── custom_cnn_best.keras
│   ├── mobilenet_head_best.keras
│   └── mobilenetv2_best.keras
│
├── evaluation/
│   ├── cnn_metrics.json
│   ├── mobilenet_metrics.json
│   ├── model_comparison.csv
│   ├── final_comparison_report.md
│   └── classification reports and training histories
│
└── outputs/
    ├── dataset_summary.csv
    ├── graphs/
    └── confusion_matrices/
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/gayathriravikumar10a-dotcom/Leaf-Disease-Classification.git
cd Leaf-Disease-Classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install tensorflow==2.16.1 numpy==1.26.4 pandas scikit-learn matplotlib seaborn pillow streamlit==1.42.2 protobuf==4.25.9
```

### 4. Prepare the dataset

Run the dataset preparation script and ensure the processed training, validation, and test folders are available under `data/processed/`.

The class mapping is provided in `data/processed/class_names.json`.

### 5. Launch the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

The trained model files are included in the repository, so model retraining is not required to run the application.

## 📌 Limitations

- The model is trained on PlantVillage dataset images.
- Predictions on real-world field images may be less reliable due to lighting, backgrounds, image quality, and environmental differences.
- The system provides predictions, not a substitute for expert agricultural diagnosis.
- Dataset class imbalance may affect individual disease categories.

## 🚀 Future Enhancements

- Test on real-world agricultural images.
- Add Grad-CAM visualizations for model interpretability.
- Improve generalization using additional field datasets.
- Explore model optimization for mobile and edge deployment.
- Provide disease-specific agricultural recommendations.

## 👩‍💻 Author

**Gayathri Ravikumar**

GitHub: [gayathriravikumar10a-dotcom](https://github.com/gayathriravikumar10a-dotcom)

---

**Project:** Leaf Disease Classification Using Custom CNN and MobileNetV2 Transfer Learning.
