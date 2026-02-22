# 🖐 Real-Time Hand Gesture Recognition using ORB

## 📌 Overview

This project implements real-time hand gesture recognition using ORB (Oriented FAST and Rotated BRIEF) feature extraction and classical machine learning techniques.

The system captures live video from a webcam, extracts ORB keypoint descriptors from a Region of Interest (ROI), converts them into a Bag of Visual Words (BoVW) histogram representation, and classifies gestures using a Support Vector Machine (SVM).

This project demonstrates practical implementation of feature extraction, clustering, supervised learning, and real-time computer vision.

---

## 🧠 Technologies Used

- Python
- OpenCV
- ORB Feature Detector & Descriptor
- Bag of Visual Words (BoVW)
- KMeans Clustering
- Support Vector Machine (SVM)
- Scikit-learn
- NumPy

---

## ⚙️ System Pipeline

### 1️⃣ Dataset Preparation

Gesture images are organized in class-wise folders:

dataset/
palm/
fist/
ok/
victory/
Each folder contains labeled images of a specific gesture.

---

### 2️⃣ ORB Feature Extraction

- Convert image to grayscale
- Detect FAST keypoints
- Compute BRIEF descriptors
- Generate binary feature descriptors

ORB provides:
- Rotation invariance
- Fast computation
- Suitability for real-time applications

---

### 3️⃣ Bag of Visual Words (BoVW)

- All ORB descriptors are clustered using KMeans
- Each cluster center represents a visual word
- Each image is converted into a fixed-length histogram
- Histogram is normalized before classification

---

### 4️⃣ Model Training (SVM)

- Histograms are used as feature vectors
- Linear SVM classifier is trained
- Probability mode enabled for confidence estimation
- Model saved as `orb_model.pkl`

---

### 5️⃣ Real-Time Gesture Recognition

- Webcam captures live frame
- Region of Interest (ROI) extracted
- ORB descriptors computed
- Histogram constructed
- SVM predicts gesture class
- Confidence score displayed

Press **'q'** to exit.

---

## 🚀 How to Run

### Step 1 – Install Dependencies

```bash
pip install opencv-python numpy scikit-learn joblib
```
Step 2 – Build Visual Vocabulary
```bash
python build_vocab.py
```

This generates:

vocabulary.pkl

Step 3 – Train the Model
```bash
python train_model.py
```

This generates:

orb_model.pkl

Step 4 – Run Real-Time Detection
```bash
python realtime_predict.py
```
## 📊 Recommended Configuration

ORB Features: 1000–1500

KMeans Clusters: 200–300

Images per Gesture: 150–300

Plain background for best performance

Good lighting conditions

## 🎯 Advantages of ORB

Fast and efficient

Rotation invariant

No patent restrictions

Suitable for real-time applications

Lightweight compared to SIFT

## ⚠ Limitations

Sensitive to extreme lighting changes

Background clutter may reduce accuracy

Performance depends on dataset diversity

## 🔮 Future Improvements

Skin color segmentation for better ROI

Majority voting across multiple frames

Confusion matrix & accuracy evaluation

Replace SVM with neural network classifier

Deploy as GUI application

Convert to deep learning-based solution

## 📈 Applications

Human-computer interaction

Touchless interfaces

Gesture-based control systems

Assistive technologies

## 👨‍💻 Author

Jatin Dhawad

B.Tech Computer Engineering

Computer Vision Project
