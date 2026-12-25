# Deep Audio-Visual Emotion Recognition — Results

## Experiment configuration

| Item | Recorded configuration |
|---|---|
| Dataset | RAVDESS_AV |
| Total clips | 1,440 |
| Emotion classes | 8 |
| Training / validation / test | 1,140 / 150 / 150 |
| Video encoder | SigLIP2 (frozen) |
| Audio encoder | Wav2Vec2 (frozen) |
| Video frames sampled per clip | 8 |
| Classifier | Trainable MLP with LayerNorm, two hidden layers, ReLU and dropout |
| Trainable parameters | 923,400 |
| Epochs | 20 |
| Batch size | 8 |
| Compute environment | CSC Roihu supercomputer |

## Validation accuracy by epoch

These values are transcribed from the submitted assignment report.

| Epoch | Validation accuracy | Epoch | Validation accuracy |
|---:|---:|---:|---:|
| 1 | 47.33% | 11 | 65.33% |
| 2 | 55.33% | 12 | 67.33% |
| 3 | 58.67% | 13 | 57.33% |
| 4 | 51.33% | 14 | 66.00% |
| 5 | 62.67% | 15 | 57.33% |
| 6 | 62.00% | 16 | 55.33% |
| 7 | **68.67%** | 17 | 60.00% |
| 8 | 62.67% | 18 | 67.33% |
| 9 | 64.00% | 19 | 60.67% |
| 10 | 61.33% | 20 | 62.00% |

The best validation accuracy was **68.67% at epoch 7**. The report records a training accuracy of **94.56% at epoch 20** and a best-checkpoint selection at epoch 7.\n\n![Validation accuracy across 20 epochs](../figures/deep-audio-visual-validation-accuracy.svg)

## Validation classification metrics

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5294 | 1.0000 | 0.6923 |
| Calm | 0.7037 | 0.7917 | 0.7451 |
| Disgust | 0.8235 | 0.8750 | 0.8485 |
| Fearful | 1.0000 | 0.2500 | 0.4000 |
| Happy | 0.9600 | 1.0000 | **0.9796** |
| Neutral | 0.7273 | 0.6667 | 0.6957 |
| Sad | 0.4483 | 0.5417 | 0.4906 |
| Surprised | 1.0000 | 0.1875 | **0.3158** |

| Overall validation metric | Value |
|---|---:|
| Accuracy | 68.67% |
| Macro F1-score | 64.59% |

## Validation confusion matrix

Rows represent true classes; columns represent predicted classes. The class order is:

`angry, calm, disgust, fearful, happy, neutral, sad, surprised`.

```text
                 angry calm disgust fearful happy neutral sad surprised
angry              18    0      0       0     0      0    0      0
calm                1   19      0       0     0      0    4      0
disgust             2    0     14       0     0      0    0      0
fearful             2    0      1       4     0      0    9      0
happy               0    0      0       0    24      0    0      0
neutral             0    3      0       0     0      8    1      0
sad                 1    5      2       0     1      2   13      0
surprised          10    0      0       0     0      1    2      3
```

The report notes that 10 of 16 surprised clips were classified as angry, and 9 of 16 fearful clips as sad. All 24 happy validation clips were classified correctly.

## Test-set result status

A test accuracy of 72.67% was mentioned in an earlier conversation, but it is **not present in the submitted PDF report currently available for verification**. It is therefore not presented as a confirmed result here. The original SLURM output file (previously identified as `out_2271270.txt`) is needed to verify any test-set metrics and their checkpoint provenance.

## Evaluation and code-history caveat

The committed training script has been corrected so that the test set is evaluated only once, after selecting the checkpoint using validation accuracy. The report above documents the historical run; it must not be represented as a result produced by the corrected code. A new run would be required to publish test metrics from the corrected evaluation procedure.

## Evidence source

- `report_assignment4-Mozafar Hayaeian Shirvan.pdf` — submitted two-page assignment report.
- `task_4.pdf` — assignment specification, used to verify the required setup and questions.
