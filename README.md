# Multimodal Emotion Recognition

A multimodal machine-learning project exploring emotion recognition from **facial expressions, speech, and audio-visual signals**. It brings together classical feature engineering, support vector machines, multimodal feature fusion, and deep learning with pretrained visual and audio encoders.

<p align="center">
  <img src="results/figures/facial-landmarks.png" alt="Facial image with detected 68-point landmarks" width="620">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Modalities-Visual%20%7C%20Audio%20%7C%20Multimodal-6f42c1" alt="Visual, audio and multimodal">
</p>

## Overview

The project is organized into four complementary components:

| Component | Approach | Main result |
|---|---|---|
| Facial emotion recognition | 68-point facial landmarks, LBP features, and a linear SVM | 72% test accuracy |
| Speech emotion recognition | MFCC and prosodic features with separate SVM classifiers | 84% test accuracy with MFCC features |
| Multimodal feature fusion | PCA-based visual/audio feature fusion and a linear SVM | 98% fixed-split test accuracy; 93% average LOSO accuracy |
| Deep audio-visual recognition | Frozen SigLIP2 and Wav2Vec2 encoders with a trainable MLP | 68.67% best validation accuracy |

The first three components use a two-class **happy vs. sadness** setting. The deep audio-visual component extends the task to eight emotion classes using RAVDESS_AV.

## Table of contents

- [Project workflow](#project-workflow)
- [Methods and implementation](#methods-and-implementation)
- [Results](#results)
- [Visual results](#visual-results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Running the notebooks](#running-the-notebooks)
- [Running the deep audio-visual experiment](#running-the-deep-audio-visual-experiment)
- [Data and pretrained assets](#data-and-pretrained-assets)
- [Limitations and scope](#limitations-and-scope)
- [References and acknowledgements](#references-and-acknowledgements)

## Project workflow

The project progresses from individual modalities to multimodal learning:

1. **Facial analysis:** detect facial landmarks, align and crop the face, extract Local Binary Pattern features, and classify expressions.
2. **Speech analysis:** derive MFCC and prosodic representations, including short-time energy and fundamental frequency, and evaluate separate classifiers.
3. **Feature-level fusion:** reduce visual and audio feature dimensions with PCA, concatenate the representations, and train a classifier. A leave-one-subject-out protocol is also used to assess subject-independent performance.
4. **Deep audio-visual learning:** sample video frames and process the audio stream with pretrained encoders, combine their representations, and train a lightweight classification head.

## Methods and implementation

### 1. Facial emotion recognition

The facial pipeline uses dlib's 68-point facial landmark predictor to locate facial geometry. The face is aligned and cropped using eye landmarks, and Local Binary Pattern (LBP) features are extracted from the normalized face representation. A linear Support Vector Machine (SVM) performs binary classification.

- Dataset subset: 100 samples from 10 actors.
- Classes: happy and sadness (50 samples per class).
- Feature representation: LBP-based visual features.
- Classifier: linear SVM.

### 2. Speech emotion recognition

The speech component evaluates acoustic and prosodic information separately.

- **MFCC branch:** 12 Mel-frequency cepstral coefficients, with pre-emphasis.
- **Prosody branch:** short-time energy, fundamental frequency (F0), voiced/unvoiced information, and voicing ratio.
- Classifier: separate polynomial-kernel SVM models for the MFCC and prosodic feature sets.

### 3. Multimodal feature fusion

The fusion component combines facial and speech-related feature vectors. PCA is fitted separately to the visual and audio features, and the reduced representations are concatenated before classification.

| Feature stream | Original dimensions | PCA components |
|---|---:|---:|
| Visual (LBP-based) | 708 | 20 |
| Audio / prosodic | 15 | 15 |
| **Fused representation** | **723** | **35** |

A linear SVM is evaluated using both a fixed train/test split and 10-fold leave-one-subject-out (LOSO) evaluation. In LOSO, the PCA transformations are fitted on each training fold only.

### 4. Deep audio-visual emotion recognition

The deep learning component uses the `mteb/RAVDESS_AV` dataset and combines two pretrained feature encoders:

- **Video:** SigLIP2 (`google/siglip2-base-patch32-256`), with eight uniformly sampled frames per clip and temporal mean pooling.
- **Audio:** Wav2Vec2 (`facebook/wav2vec2-base`), processing audio at 16 kHz with masked temporal mean pooling.
- **Fusion and classification:** concatenated audio/video embeddings are passed to an MLP with LayerNorm, two hidden layers, ReLU activations, and dropout.
- **Training strategy:** both pretrained encoders are frozen; only the 923,400-parameter MLP is trained.
- **Compute:** CUDA on the CSC Roihu supercomputer.

The experiment contains 1,440 clips across eight classes: angry, calm, disgust, fearful, happy, neutral, sad, and surprised. The subject-independent split contains 1,140 training, 150 validation, and 150 test clips.

## Results

The following values are the recorded results of the completed experiments. Detailed metrics and confusion matrices are available in the linked result reports.

### Summary

| Component | Evaluation | Result |
|---|---|---:|
| Facial emotion recognition | Test accuracy | **72%** |
| Speech — prosodic features | Test accuracy | **62%** |
| Speech — MFCC features | Test accuracy | **84%** |
| Multimodal fusion | Fixed-split test accuracy | **98%** |
| Multimodal fusion | Average 10-fold LOSO accuracy | **93%** |
| Deep audio-visual recognition | Best validation accuracy (epoch 7) | **68.67%** |
| Deep audio-visual recognition | Training accuracy (epoch 20) | **94.56%** |

### Facial emotion recognition

Test confusion matrix (class order: happy, sadness):

```text
[[25,  0],
 [14, 11]]
```

The model correctly identified all happy test samples; the recorded test accuracy was 72%.

### Speech emotion recognition

| Feature set | Training accuracy | Test accuracy |
|---|---:|---:|
| Prosodic features | 84% | 62% |
| MFCC features | 96% | 84% |

### Multimodal feature fusion

| Model/input | Test accuracy |
|---|---:|
| Visual-only | 84% |
| Audio-only | 86% |
| **Multimodal fusion** | **98%** |

The fused model recorded 100% training accuracy. Its test confusion matrix (class order: happy, sadness) was:

```text
[[25,  0],
 [ 1, 24]]
```

The average accuracy across the 10 LOSO folds was **93%**. The per-subject results and full fixed-split metrics are documented in [the multimodal feature-fusion report](results/metrics/multimodal-feature-fusion.md).

### Deep audio-visual recognition

The best validation accuracy was **68.67% at epoch 7**. Training accuracy reached **94.56% at epoch 20**. The validation classification report recorded a macro F1-score of **64.59%**.

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5294 | 1.0000 | 0.6923 |
| Calm | 0.7037 | 0.7917 | 0.7451 |
| Disgust | 0.8235 | 0.8750 | 0.8485 |
| Fearful | 1.0000 | 0.2500 | 0.4000 |
| Happy | 0.9600 | 1.0000 | **0.9796** |
| Neutral | 0.7273 | 0.6667 | 0.6957 |
| Sad | 0.4483 | 0.5417 | 0.4906 |
| Surprised | 1.0000 | 0.1875 | 0.3158 |

The complete epoch-by-epoch training log metrics, confusion matrix, and classification report are available in [the deep audio-visual results report](results/metrics/deep-audio-visual-recognition.md).

## Visual results

The repository includes representative outputs from the feature extraction and modeling pipelines.

### Facial analysis

<p align="center">
  <img src="results/figures/face-input.png" alt="Input facial image" width="32%">
  <img src="results/figures/facial-landmarks.png" alt="Detected facial landmarks" width="32%">
  <img src="results/figures/face-alignment.png" alt="Aligned and cropped face" width="32%">
</p>

### Speech feature extraction

<p align="center">
  <img src="results/figures/speech-waveform.png" alt="Speech waveform" width="48%">
  <img src="results/figures/speech-frequency-spectrum.png" alt="Speech frequency spectrum" width="48%">
</p>
<p align="center">
  <img src="results/figures/mfcc-features.png" alt="MFCC feature visualization" width="48%">
  <img src="results/figures/pitch-contour.png" alt="Estimated fundamental frequency contour" width="48%">
</p>

### Deep audio-visual training

<p align="center">
  <img src="results/figures/deep-audio-visual-validation-accuracy.svg" alt="Validation accuracy across 20 training epochs" width="78%">
</p>

## Repository structure

```text
.
├── data/
│   ├── feature-matrices/       # Supporting .mat feature matrices
│   └── mean.csv
├── docs/
│   └── images/                 # Supporting input image
├── experiments/
│   └── deep_audio_visual/
│       ├── requirements.txt
│       └── scripts/
│           └── run.sh          # CSC SLURM job script
├── models/
│   └── face-landmarks/         # dlib 68-point predictor location
├── notebooks/
│   ├── 01_facial_emotion_recognition.ipynb
│   ├── 02_speech_emotion_recognition.ipynb
│   └── 03_multimodal_feature_fusion.ipynb
├── results/
│   ├── figures/
│   └── metrics/
├── src/
│   ├── classical/
│   │   ├── face_lib.py
│   │   └── f0_lib.py
│   └── deep_learning/
│       ├── av_emotion.py
│       └── train.py
└── README.md
```

## Getting started

### Requirements

The classical notebooks and deep audio-visual experiment use separate dependency sets.

- Python 3.10 is the main environment for the classical notebooks.
- Jupyter Notebook or JupyterLab is required to run the notebooks.
- The deep audio-visual component requires PyTorch, Transformers, Hugging Face Datasets, and video/audio decoding libraries. Its dependencies are listed separately.

Clone the repository:

```bash
git clone https://github.com/Mozafar-hayaeian/Multimodal-Emotion-Recognition.git
cd Multimodal-Emotion-Recognition
```

### Classical notebooks

Install the libraries used by the notebooks in a Python 3.10 environment. The notebooks use NumPy, SciPy, pandas, Matplotlib, scikit-learn, scikit-image, dlib, librosa, and python_speech_features.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib scikit-learn scikit-image dlib librosa python_speech_features jupyter
```

Launch Jupyter:

```bash
jupyter lab
```

Open the notebooks in numerical order. They load the supporting feature matrices from `data/feature-matrices/`.

### Deep audio-visual environment

Create a separate environment for the deep learning component. Install the dependencies from its requirements file:

```bash
python -m venv .venv-av
```

Activate the environment and run:

```bash
python -m pip install --upgrade pip
python -m pip install -r experiments/deep_audio_visual/requirements.txt
```

The experiment uses CUDA when available. Model weights are obtained through the Hugging Face Transformers interface, and the dataset is loaded through Hugging Face Datasets.

## Running the notebooks

Run the notebooks in order:

1. [Facial emotion recognition](notebooks/01_facial_emotion_recognition.ipynb)
2. [Speech emotion recognition](notebooks/02_speech_emotion_recognition.ipynb)
3. [Multimodal feature fusion](notebooks/03_multimodal_feature_fusion.ipynb)

The notebooks use the feature matrices stored in `data/feature-matrices/`. The facial pipeline also requires the dlib 68-point landmark predictor at:

```text
models/face-landmarks/shape_predictor_68_face_landmarks.dat
```

See [the model directory notes](models/face-landmarks/README.md) before obtaining or redistributing the predictor. The model's original terms must be respected.

## Running the deep audio-visual experiment

From the repository root, the training script can be launched with:

```bash
python src/deep_learning/train.py --epochs 20 --batch-size 8 --num-frames 8 --subject-independent
```

Useful options include:

- `--dataset-path`: local dataset directory or Hugging Face dataset ID. Defaults to `mteb/RAVDESS_AV`.
- `--cache-dir`: Hugging Face cache directory.
- `--output-dir`: checkpoint output directory.
- `--device`: computation device; CUDA is selected automatically when available.

For the original CSC environment, the repository includes [a SLURM submission script](experiments/deep_audio_visual/scripts/run.sh). Review its account, partition, resource, and dataset paths for your own CSC project allocation before submitting. The script expects a `slurm_log/` directory in the repository root:

```bash
mkdir -p slurm_log
sbatch experiments/deep_audio_visual/scripts/run.sh
```

## Data and pretrained assets

- The classical notebooks use the supporting `.mat` feature matrices included in `data/feature-matrices/`.
- The deep audio-visual experiment uses the RAVDESS_AV dataset via Hugging Face Datasets (or a local dataset directory).
- SigLIP2 and Wav2Vec2 pretrained weights are loaded through Transformers.
- The dlib facial landmark predictor is a separate asset. Check its original license and redistribution conditions before sharing or using it commercially.
- Do not upload private recordings, raw personal data, credentials, or assets whose redistribution terms do not permit publication.

## Limitations and scope

- The first three components focus on binary happy/sadness recognition; the deep audio-visual experiment uses eight emotion classes.
- The classical notebooks use prepared feature matrices for parts of their workflows; they are not a single end-to-end application that automatically processes arbitrary raw recordings.
- The deep audio-visual model freezes both pretrained encoders and trains only the fusion/classification MLP.
- The reported metrics belong to their stated evaluation protocols. In particular, the 98% fixed-split fusion accuracy and 93% LOSO average are different evaluations and should not be compared as if they were the same split.
- This repository is an experimental research and engineering project, not a production-ready emotion assessment system. Emotion labels are task-specific model predictions and should not be treated as reliable judgments of a person's internal state.

## References and acknowledgements

- [RAVDESS_AV on Hugging Face](https://huggingface.co/datasets/mteb/RAVDESS_AV)
- [SigLIP2](https://huggingface.co/google/siglip2-base-patch32-256)
- [Wav2Vec2 Base](https://huggingface.co/facebook/wav2vec2-base)
- [dlib](http://dlib.net/)

## License

No license has been selected for this repository yet. Until a license is added, all rights are reserved by default; do not assume the code can be reused, modified, or redistributed.
