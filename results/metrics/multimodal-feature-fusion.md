# Multimodal Feature Fusion — Results

## Method

The experiment combines visual facial features and prosodic audio features. PCA is fitted on the training data for each modality, the reduced representations are concatenated, and a linear SVM is trained on the fused representation.

| Item | Configuration |
|---|---:|
| Original visual feature dimensions | 708 |
| Original audio/prosodic feature dimensions | 15 |
| Visual PCA components | 20 |
| Audio PCA components | 15 |
| Fused feature dimensions | 35 |
| Classifier | Linear SVM |
| Evaluation protocol | Fixed train/test split and 10-fold leave-one-subject-out (LOSO) |

## Fixed-split results

| Model/input | Test accuracy |
|---|---:|
| Visual-only | 84% |
| Audio-only | 86% |
| Multimodal fusion | **98%** |

The fused model's recorded training accuracy was 100%, and its recorded test accuracy was 98%.

### Confusion matrices

Training confusion matrix:

```text
[[25,  0],
 [ 0, 25]]
```

Testing confusion matrix:

The saved result recorded for the fused test split is:

```text
[[25,  0],
 [ 1, 24]]
```

The class-label order is 1 = happy and 2 = sadness. The first row is happy and the second row is sadness.

## Subject-independent evaluation

The notebook implements 10-fold LOSO evaluation. For each held-out subject, the PCA transformations are fitted using only the other subjects' data, then the fused features are used to train and evaluate a linear SVM.

**Recorded average LOSO accuracy: 93%.**

| Subject ID | Test accuracy |
|---:|---:|
| 1 | 90% |
| 2 | 80% |
| 3 | 100% |
| 4 | 90% |
| 5 | 90% |
| 7 | 100% |
| 8 | 100% |
| 9 | 100% |
| 10 | 80% |
| 12 | 100% |

The combined dataset contains 100 samples and the subject IDs are 1, 2, 3, 4, 5, 7, 8, 9, 10, and 12.

## Evidence and reproducibility notes

- The current notebook is `notebooks/03_multimodal_feature_fusion.ipynb`.
- The feature matrices are loaded from `data/feature-matrices/lab3_data.mat`.
- The notebook currently contains code but no saved execution outputs.
- The numerical results above are transcribed from the original exercise outputs supplied in the conversation. They have not been independently regenerated from the committed notebook in this session.
- Do not interpret the 98% fixed-split result and the 93% LOSO average as the same evaluation protocol. LOSO is the subject-independent evaluation.

## Current limitations

- The current notebook does not save per-subject LOSO metrics to a CSV; the fold results above are preserved from the original output supplied by the user.
- Precision, recall, and F1 for the fixed split are not included in the currently available evidence.
- The class ordering for the fixed-split confusion matrices is confirmed: 1 = happy and 2 = sadness.
