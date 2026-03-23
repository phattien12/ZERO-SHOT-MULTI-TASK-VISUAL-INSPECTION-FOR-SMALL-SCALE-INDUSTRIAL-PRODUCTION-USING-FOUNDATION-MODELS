# 🚀 Industrial Anomaly Detection & Vision-Language System (MVTec AD)

<p align="center">
  <b>Deep Learning • Anomaly Detection • Vision-Language • Industrial AI</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-red?logo=pytorch&style=flat-square">
  <img src="https://img.shields.io/badge/Dataset-MVTec_AD-green?style=flat-square">
  <img src="https://img.shields.io/badge/Task-Anomaly_Detection-blue?style=flat-square">
  <img src="https://img.shields.io/badge/Platform-Colab-orange?style=flat-square">
</p>

---

## 📌 Overview

This project builds a **comprehensive Industrial AI system** for **Anomaly Detection on MVTec AD**, integrating:

### ✨ Core Capabilities

* 🔍 **Anomaly Detection (One-Class Learning)**
* 🧠 **Feature Extraction (EVA + ConvNeXtV2)**
* 🧩 **Feature Fusion & Ensemble Learning**
* 📊 **Prototype-based Detection (Cosine Distance)**
* 🧠 **PatchCore / Reverse Distillation / STFPM**
* 🤖 **Vision-Language Models (CLIP, SigLIP, BLIP-2, ALIGN)**
* 🧠 **Grounded Vision Transformer (Custom)**
* 🧩 **Visual Prompt Ensemble (Custom Fusion)**
* 🧠 **Segment Anything (SAM, SAM-HQ)**

> ⚡ Entire system runs in **ONE `.ipynb` file on Google Colab**

---

## ⚙️ Installation

```bash id="inst1"
pip install timm opencv-python einops kaggle
pip install torch torchvision
pip install diffusers transformers accelerate
pip install ftfy regex tqdm open_clip_torch
pip install segment-anything fastsam
```

---

## 📂 Dataset

### 🏭 MVTec AD Dataset

* Industrial anomaly detection benchmark
* Categories: bottle, cable, capsule, etc.

```bash id="data1"
kaggle datasets download -d ipythonx/mvtec-ad
unzip mvtec-ad.zip -d mvtec
```

### 🧠 Training Strategy

* **One-class learning** → only train on `good` samples
* Detect anomalies via **distance in feature space**

---

## 🧠 Models

### 1️⃣ Feature Extractors (Backbone)

```python id="feat1"
eva = timm.create_model("eva02_base_patch14_224", pretrained=True)
convnext = timm.create_model("convnextv2_base", pretrained=True)
```

✔ Transformer + CNN hybrid features
✔ Strong representation learning

---

### 2️⃣ Feature Fusion

```python id="fusion1"
torch.cat([eva_feat, conv_feat], dim=1)
```

✔ Multi-model ensemble
✔ Improved anomaly separation

---

### 3️⃣ Prototype Learning

```python id="proto1"
good_proto = fusion_feat.mean(dim=0)
```

✔ Represent normal distribution
✔ Compare via cosine distance

---

### 4️⃣ PatchCore

```python id="patch1"
torch.cdist(feat, memory_bank)
```

✔ Memory bank-based anomaly detection
✔ State-of-the-art industrial method

---

### 5️⃣ Reverse Distillation

```python id="rd1"
F.mse_loss(student_feat, teacher_feat)
```

✔ Teacher–Student learning
✔ Detect abnormal reconstruction

---

### 6️⃣ STFPM (Feature Matching)

✔ Multi-layer feature alignment
✔ Robust anomaly scoring

---

### 7️⃣ Vision-Language Models

#### CLIP / OpenCLIP

```python id="clip1"
clip.load("ViT-B/32")
```

#### SigLIP

```python id="siglip1"
AutoModel.from_pretrained("google/siglip-base-patch16-224")
```

#### BLIP-2

```python id="blip1"
Blip2ForConditionalGeneration.from_pretrained(...)
```

#### ALIGN

```python id="align1"
AlignModel.from_pretrained("kakaobrain/align-base")
```

✔ Zero-shot classification
✔ Image-text reasoning
✔ Explainable AI

---

### 8️⃣ Segmentation Models

#### SAM

```python id="sam1"
SamAutomaticMaskGenerator
```

#### SAM-HQ

✔ High-quality segmentation masks

---

### 9️⃣ Grounded Vision Transformer (Custom)

```python id="gvit1"
class GroundedVisionTransformer(nn.Module):
```

✔ Combine anomaly + visual tokens
✔ Transformer-based reasoning

---

### 🔟 Visual Prompt Ensemble

```python id="vpem1"
class VisualPromptEnsemble(nn.Module):
```

✔ Learnable prompts
✔ Attention-based feature fusion

---

## 🏋️ Training & Inference

### Feature Extraction

* EVA + ConvNeXt embeddings
* L2 normalization

### Anomaly Detection

* Cosine distance to prototype
* Memory bank (PatchCore)

### Teacher–Student Learning

* Reverse Distillation
* STFPM scoring

### Vision-Language

* Image-text similarity
* Zero-shot classification

---

## 📊 Evaluation

### Metrics

* ROC-AUC
* ROC Curve

```python id="eval1"
roc_auc_score(labels, scores)
```

---

## 🎨 Visualization

### 🔍 Anomaly Detection

* Score-based visualization
* Green = normal, Red = anomaly

### 🧩 Segmentation

* SAM mask overlays

### 🧠 Vision-Language

* CLIP similarity scores
* BLIP-2 explanations

---

## ▶️ How to Run

### ✅ Google Colab (Recommended)

1. Upload `.ipynb`
2. Upload `kaggle.json`
3. Run all cells

Done ✅

---

## 📁 Project Structure

```id="struct1"
📦 anomaly-ai-system
 ┣ 📜 anomaly_system.ipynb   # MAIN FILE
 ┣ 📂 mvtec/                 # dataset
 ┣ 📂 features/              # embeddings
 ┗ 📜 README.md
```

---

## 🚀 Use Cases

* 🏭 Industrial defect detection
* 🧠 Smart manufacturing (AI inspection)
* 🔬 Research in anomaly detection
* 🤖 Explainable AI systems

---

## 💡 Key Highlights

* ✅ Multi-model feature fusion (EVA + ConvNeXt)
* ✅ Combines **3 anomaly methods**
* ✅ Integrates **Vision-Language AI**
* ✅ Custom Transformer architecture
* ✅ End-to-end pipeline

---

## 🚀 Future Improvements

* Train on multiple MVTec categories
* Add pixel-level anomaly maps
* Optimize real-time inference
* Deploy to edge devices

---

<p align="center">
🔥 Research-level AI system combining CV + NLP + Transformer + Anomaly Detection
</p>

<p align="center">
⭐ Star this repo if you found it useful!
</p>
