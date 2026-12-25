# Deep Audio-Visual Emotion Recognition — Results

## Experiment configuration

| Item | Recorded configuration |
|---|---|
| Dataset | `mteb/RAVDESS_AV` |
| Total clips | 1,440 |
| Emotion classes | Angry, Calm, Disgust, Fearful, Happy, Neutral, Sad, Surprised |
| Training / validation / test | 1,140 / 150 / 150 |
| Split | Subject-independent |
| Device | CUDA |
| Video encoder | SigLIP2 (frozen) |
| Audio encoder | Wav2Vec2 (frozen) |
| Video frames sampled per clip | 8 |
| Classifier | Trainable MLP |
| Trainable parameters | 923,400 |
| Epochs | 20 |
| Batch size | 8 |
| Training steps per epoch | 143 |

## Training and evaluation metrics by epoch

All values below are transcribed from the supplied `out_2271270.txt` log. Losses are the epoch-level averages printed by the training script.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Logged test loss | Logged test accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.8117 | 30.96% | 1.2604 | 47.33% | 1.3794 | 42.67% |
| 2 | 1.2243 | 50.53% | 1.0496 | 55.33% | 1.1844 | 53.33% |
| 3 | 0.9978 | 61.32% | 1.1432 | 58.67% | 1.0380 | 61.33% |
| 4 | 0.8428 | 67.19% | 1.6347 | 51.33% | 1.0901 | 60.67% |
| 5 | 0.7130 | 73.07% | 1.2140 | 62.67% | 0.9469 | 70.67% |
| 6 | 0.6544 | 75.79% | 1.2387 | 62.00% | 0.9856 | 66.00% |
| 7 | 0.5242 | 81.05% | 1.1749 | **68.67%** | 1.0963 | 66.00% |
| 8 | 0.4885 | 81.67% | 1.8530 | 62.67% | 1.2613 | 70.67% |
| 9 | 0.4688 | 82.37% | 1.5020 | 64.00% | 1.0788 | 72.67% |
| 10 | 0.4198 | 84.65% | 1.6834 | 61.33% | 1.1151 | 72.67% |
| 11 | 0.3579 | 86.75% | 1.6174 | 65.33% | 0.9619 | 72.67% |
| 12 | 0.3009 | 88.25% | 1.6865 | 67.33% | 0.9612 | 76.00% |
| 13 | 0.3109 | 87.46% | 2.4166 | 57.33% | 1.2786 | 66.67% |
| 14 | 0.3772 | 86.14% | 2.0173 | 66.00% | 1.2591 | 70.00% |
| 15 | 0.2701 | 89.21% | 2.6323 | 57.33% | 1.6672 | 66.00% |
| 16 | 0.3347 | 88.42% | 3.1655 | 55.33% | 1.6898 | 67.33% |
| 17 | 0.2450 | 90.79% | 2.7932 | 60.00% | 1.6208 | 68.00% |
| 18 | 0.2101 | 92.37% | 2.1242 | 67.33% | 1.4169 | 72.00% |
| 19 | 0.2045 | 92.98% | 2.9143 | 60.67% | 1.5481 | 70.67% |
| 20 | 0.1605 | **94.56%** | 2.7028 | 62.00% | 1.5293 | 72.67% |

The best validation accuracy was **68.67% at epoch 7**. The highest training accuracy was **94.56% at epoch 20**.

![Validation accuracy across 20 epochs](../figures/deep-audio-visual-validation-accuracy.svg)

### Important evaluation note

The original completed run logged test loss and test accuracy after every epoch. These epoch-wise values are preserved as part of the experiment record. Because the test set was inspected repeatedly during training, the epoch-wise test values should be treated as diagnostic history rather than as an unbiased, independently held-out final test estimate.

The checkpoint was selected using validation accuracy, with the best validation checkpoint at epoch 7. The classification report and confusion matrix below are the validation results associated with that selected checkpoint. The reported experiment is a completed run; the metrics in this document preserve its recorded outputs.

## Classification report and confusion matrix

The completed experiment's report identifies the following classification report and confusion matrix as validation-set results for the selected checkpoint.

| Emotion | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Angry | 0.5294 | 1.0000 | 0.6923 | 18 |
| Calm | 0.7037 | 0.7917 | 0.7451 | 24 |
| Disgust | 0.8235 | 0.8750 | 0.8485 | 16 |
| Fearful | 1.0000 | 0.2500 | 0.4000 | 16 |
| Happy | 0.9600 | 1.0000 | **0.9796** | 24 |
| Neutral | 0.7273 | 0.6667 | 0.6957 | 12 |
| Sad | 0.4483 | 0.5417 | 0.4906 | 24 |
| Surprised | 1.0000 | 0.1875 | **0.3158** | 16 |

| Overall metric | Value |
|---|---:|
| Accuracy | 68.67% |
| Macro precision | 77.40% |
| Macro recall | 66.41% |
| Macro F1-score | 64.59% |
| Weighted precision | 76.08% |
| Weighted recall | 68.67% |
| Weighted F1-score | 66.00% |
| Total support | 150 |

Confusion matrix (rows = true class, columns = predicted class). Class order: `angry, calm, disgust, fearful, happy, neutral, sad, surprised`.

```text
[[18,  0,  0,  0,  0,  0,  0,  0],
 [ 1, 19,  0,  0,  0,  0,  4,  0],
 [ 2,  0, 14,  0,  0,  0,  0,  0],
 [ 2,  0,  1,  4,  0,  0,  9,  0],
 [ 0,  0,  0,  0, 24,  0,  0,  0],
 [ 0,  3,  0,  0,  0,  8,  1,  0],
 [ 1,  5,  2,  0,  1,  2, 13,  0],
 [10,  0,  0,  0,  0,  1,  2,  3]]
```

Notable class-level observations from this matrix:
- All 24 happy samples were classified correctly.
- 10 of 16 surprised samples were classified as angry.
- 9 of 16 fearful samples were classified as sad.
- Surprised had the lowest F1-score (0.3158), while happy had the highest (0.9796).

## Experiment record

The metrics in this report document the completed run represented by the original SLURM output. Epoch-wise training, validation, and test logs are retained as recorded experiment history. The validation classification report above corresponds to the selected checkpoint.

## Evidence source

- Original SLURM training output (`out_2271270.txt`) — recorded training and evaluation metrics.

## Reproduction note

The preserved source log contains test metrics recorded after each epoch. The current checked-in training script has a different evaluation sequence: it selects the checkpoint using validation accuracy and evaluates the test split once afterward. Consequently, the historical epoch-wise test series is retained as a record of the completed run and is not expected to be regenerated by the current script exactly as written. The validation checkpoint metrics remain the primary reported model-selection results.
