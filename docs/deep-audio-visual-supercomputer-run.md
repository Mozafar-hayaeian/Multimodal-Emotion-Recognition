# Deep Audio-Visual Training on CSC Roihu

## What was run

The deep audio-visual component was trained on the **CSC Roihu supercomputer** as a SLURM batch job. It was not run as one of the local Jupyter notebooks.

The checked-in workflow connects the scheduler configuration in `experiments/deep_audio_visual/scripts/run.sh` to the Python training entry point in `src/deep_learning/train.py`.

## Execution sequence

1. **Prepare the CSC job environment.** The SLURM script requests a GPU node and loads the CSC `python-pytorch/2.10` module.
2. **Locate the dataset and model cache.** The run uses a local RAVDESS_AV dataset directory on scratch storage. Hugging Face model weights for SigLIP2 and Wav2Vec2 are cached under the configured Hugging Face cache directory.
3. **Submit the batch job.** Create the log directory and submit the script with `sbatch`.
4. **Load and split the dataset.** The Python entry point loads the 1,440-clip RAVDESS_AV dataset and creates a subject-independent train/validation/test split.
5. **Prepare audio and video inputs.** Eight video frames are sampled uniformly from each clip. Audio is converted to mono and resampled to 16 kHz for Wav2Vec2.
6. **Extract and fuse representations.** Frozen SigLIP2 and Wav2Vec2 encoders produce visual and audio representations. The embeddings are concatenated and passed to a trainable MLP.
7. **Train and evaluate.** The MLP is trained for 20 epochs in the recorded configuration. The best checkpoint is selected using validation accuracy; the training entry point then evaluates the selected checkpoint on the test split.
8. **Keep the run record.** SLURM standard output/error logs and the model output directory preserve the run's logs, checkpoint, and label metadata. The reported metrics are summarized in [the experiment results](../results/metrics/deep-audio-visual-recognition.md).

## Recorded compute configuration

The checked-in SLURM script records this configuration for the original CSC allocation:

| Resource | Recorded setting |
|---|---|
| Supercomputer | CSC Roihu |
| Scheduler | SLURM |
| GPU | 1 × NVIDIA GH200 |
| CPUs | 32 |
| Memory request | 217,086 MB |
| Wall-time request | 15 minutes |
| PyTorch environment | CSC `python-pytorch/2.10` module |
| Training epochs | 20 |
| Batch size | 8 |
| Frames per video | 8 |
| Dataset | `mteb/RAVDESS_AV` (local scratch copy for the recorded job) |

The allocation identifier, partition, and scratch/cache locations in the script are specific to the original CSC project. They are not portable credentials or universal CSC settings. Replace them with the values assigned to your own CSC project before submitting a new job.

## Submitting the job

From the repository root on the CSC environment:

```bash
mkdir -p slurm_log
sbatch experiments/deep_audio_visual/scripts/run.sh
```

The script's `#SBATCH` directives configure the job. SLURM writes standard output and error files under `slurm_log/`. The training program writes its selected checkpoint and label metadata to the configured output directory (the original script uses `./ckpt`).

## Reproducing the recorded setup elsewhere

The script contains environment-specific module, account, partition, dataset, and cache paths. Before reusing it:

- Replace the CSC account and partition with those available to your allocation.
- Set the dataset path to a directory containing the expected RAVDESS_AV data, or omit the local path to use the Hugging Face dataset identifier where network access and policy permit.
- Set a writable Hugging Face cache directory.
- Check the available GPU type, memory, CPU count, and wall-time limits.
- Install the separate dependencies listed in `experiments/deep_audio_visual/requirements.txt` if you are not using the matching CSC PyTorch module.

The completed experiment and its recorded metrics are already documented in this repository. These instructions describe the execution setup; they do not imply that the original experiment still needs to be run.

## Note on historical logs and the checked-in training script

The preserved experiment report transcribes an original SLURM log that contains epoch-wise test metrics. The current checked-in `src/deep_learning/train.py` instead evaluates the test split once after selecting the best validation checkpoint. These are not identical evaluation procedures. The historical test values are therefore retained as experiment history, not presented as an unbiased final test estimate or as output guaranteed to be reproduced by the current script revision.
