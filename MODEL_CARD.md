
# Flower Identifier AI — Model Card

## 1. Model Overview

**Model Name:** Flower Identifier AI  
**Model Type:** Image Classification  
**Architecture:** MobileNetV2 with Transfer Learning  
**Framework:** TensorFlow / Keras  
**Input Size:** 224 × 224 RGB image  
**Output:** Probability scores for five flower categories.

Flower Identifier AI is a computer vision model that identifies the most likely category of a flower in an uploaded photograph.

## 2. Intended Use

The model is designed for:
- Educational demonstrations of image classification.
- Learning and experimenting with transfer learning.
- Identifying five supported flower categories from photographs.

### Supported Categories

1. Daisy
2. Dandelion
3. Roses
4. Sunflowers
5. Tulips

### Out-of-Scope Uses

The model is not designed for:
- Identifying every plant or flower species.
- Determining whether a plant is edible or poisonous.
- Medical, agricultural safety, or other critical decisions.
- Replacing expert botanical identification.

## 3. Training Dataset

**Dataset:** TensorFlow Flowers (`tf_flowers`)  
**Total Images:** 3,670  
**Dataset Licence:** Creative Commons Attribution 2.0 (CC BY 2.0)

| Category | Images |
|---|---:|
| Daisy | 633 |
| Dandelion | 898 |
| Roses | 641 |
| Sunflowers | 699 |
| Tulips | 799 |
| **Total** | **3,670** |

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 2,569 |
| Validation | 550 |
| Testing | 551 |

A stratified split was used to preserve the class distribution.

## 4. Model Architecture

The model uses MobileNetV2 pretrained on ImageNet as its feature extraction backbone.

Additional layers:
- Random horizontal flipping
- Random rotation
- Random zoom
- MobileNetV2 preprocessing
- Global Average Pooling
- Dropout (0.2)
- Dense output layer with 5 neurons and softmax activation

## 5. Training Configuration

**Optimizer:** Adam  
**Initial Training:** 10 epochs  
**Fine-Tuning:** 5 epochs  
**Fine-Tuning Learning Rate:** 0.00001  
**Loss Function:** Sparse Categorical Crossentropy  
**Batch Size:** 32  
**Image Dimensions:** 224 × 224

The pretrained MobileNetV2 base was initially frozen. During fine-tuning, the final 30 layers were made trainable, while Batch Normalization layers remained frozen.

## 6. Evaluation Results

The model was evaluated using 551 held-out test images.

| Metric | Result |
|---|---:|
| Test Accuracy | 90.56% |
| Test Loss | 0.3086 |
| Validation Accuracy after initial training | 87.09% |
| Validation Accuracy after fine-tuning | 89.27% |

### Classification Performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Daisy | 0.94 | 0.86 | 0.90 |
| Dandelion | 0.93 | 0.92 | 0.93 |
| Roses | 0.90 | 0.90 | 0.90 |
| Sunflowers | 0.88 | 0.96 | 0.92 |
| Tulips | 0.88 | 0.88 | 0.88 |

## 7. Limitations

- The model recognises only five trained flower categories.
- Predictions may be inaccurate for poor-quality or unfamiliar images.
- Similar-looking flowers may be confused.
- The model has not yet been validated on a broad collection of out-of-scope flowers and non-flower images.
- A validated confidence threshold and rejection mechanism have not yet been implemented.
- A separate CNN-from-scratch baseline comparison has not been completed.

## 8. Ethical Considerations

The model is intended for educational and informational purposes.

Users should not rely on its predictions for food safety, plant toxicity, medical decisions, or other safety-critical applications.

Images uploaded to the application should be images that users have permission to share.

## 9. Deployment

**Application:** Flower Identifier AI  
**Backend:** FastAPI  
**Frontend:** HTML, CSS and JavaScript  
**Hosting:** Render

**Live Demo:** https://flower-identifier-ai.onrender.com

**GitHub Repository:** https://github.com/sharansakthiVel/flower-identifier-ai

## 10. Model Files

- `flower_model.keras` — Trained classification model.
- `class_names.json` — Supported flower categories.
- `app.py` — FastAPI application.
- `Flower_Identifier_AI.ipynb` — Model development notebook.

## 11. Future Improvements

- Implement a confidence-based rejection mechanism.
- Test the model on more real-world flower photographs.
- Add support for additional flower categories.
- Train and compare a CNN model from scratch.
- Improve the user interface and prediction experience.

---

**Project:** Flower Identifier AI  
**Project Area:** Artificial Intelligence and Computer Vision  
**Purpose:** Educational Flower Image Classification
