# Skin Disease Classification with Grad-CAM

A demo of my published work on classifying eczema, melanoma and psoriasis from skin images with deep learning. Grad-CAM shows which parts of the image the model looks at.

## The paper

**Leveraging deep learning for classifying common skin diseases in Bangladesh with Grad-CAM explainability**
Md. Shamim Parvej, Kaysun Molla, Shahid Rahman, Nazim Uddin, Md. Rahatul Islam, Ferdib-Al-Islam, K. M. Danial Sadad.
AIP Conference Proceedings 3410, 020053 (2026). https://doi.org/10.1063/5.0329124

This work started as my bachelor's thesis at Northern University of Business and Technology Khulna.

In the paper we built a dataset of 6,870 images in three classes (eczema, melanoma, psoriasis). It was split 70/15/15 into 4,810 training, 1,030 validation and 1,030 test images. All images were resized to 224×224 and normalized. We compared four ImageNet models with transfer learning.

| Model | Training accuracy | Test accuracy |
|---|---|---|
| ResNet-50 | 96% | 95% |
| InceptionV3 | 95% | 93% |
| MobileNetV2 | 95% | 92% |
| DenseNet121 | 93% | 91% |

ResNet-50 did best. Its ROC AUC was 0.97 for eczema, 0.96 for melanoma and 0.97 for psoriasis. Grad-CAM on ResNet-50 showed the model focusing on red, inflamed patches for eczema, on dark irregular lesions for melanoma and on scaly skin for psoriasis.

Training setup for ResNet-50 in the paper:
- 50 layers frozen
- Dropout 0.5
- Categorical cross-entropy loss
- Adam optimizer
- Up to 40 epochs
- Early stopping with patience 20

## What this notebook is

The original thesis code and the full dataset are no longer available. So this notebook is a rebuild of the paper's best model on a smaller dataset. I made it for a live demo in the Parallel Image Processing and Pattern Recognition course at the University of Debrecen.

It is not the original training code, and its numbers are not the paper's numbers.

What it does:
1. Downloads DermNet from Kaggle and takes 400 random images per class (1,200 in total).
2. Splits them 70/15/15 (840 / 180 / 180).
3. Fine-tunes ResNet-50 with the paper's settings (50 frozen layers, dropout 0.5, categorical cross-entropy, Adam, 40 epochs, early stopping patience 20). Because the dataset is small, I added data augmentation (flips, rotation, zoom, contrast) and a learning rate scheduler.
4. Plots accuracy and loss curves, a confusion matrix and ROC curves.
5. Runs Grad-CAM on test images.
6. Has a live demo cell. You upload a skin photo and get the prediction with its Grad-CAM heatmap.
7. Compares CPU and GPU speed for ResNet-50.

## Demo results

Test accuracy is **81.1%** on 180 test images.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Eczema | 0.787 | 0.800 | 0.793 |
| Melanoma | 0.826 | 0.950 | 0.884 |
| Psoriasis | 0.820 | 0.683 | 0.745 |

The gap from the paper is expected. The demo uses about a sixth of the paper's data. Psoriasis is the weakest class, and the paper also found that eczema and psoriasis get mixed up most often.

CPU vs GPU on a Colab T4 (batch of 32 images):
- Inference: 4.20 s on CPU, 0.21 s on GPU (about 20× faster)
- Training step: 24.93 s on CPU, 0.26 s on GPU (about 98× faster)

## How to run

1. Open `SkinDisease_detection.ipynb` in Google Colab with a GPU runtime.
2. Add your Kaggle API token as a Colab secret called `KAGGLE_API_TOKEN`.
3. Run the cells from the top. Training takes about 13 minutes on a T4.

Main libraries are TensorFlow/Keras, scikit-learn, OpenCV, Matplotlib and kagglehub.

## Note

This is a research demo. It is not a medical tool and should not be used for diagnosis.
