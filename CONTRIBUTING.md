# Contributing

Thank you for your interest in improving Multimodal Emotion Recognition.

## Before making a change

- Open an issue to describe substantial bug fixes or proposed features.
- Keep changes focused and explain the motivation.
- Do not add private recordings, personal data, credentials, model checkpoints, or datasets unless their redistribution terms clearly allow it.
- Preserve the distinction between fixed-split and subject-independent evaluation results.

## Development setup

Use Python 3.10 for the classical notebooks:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
```

The deep audio-visual pipeline has a separate dependency file at `experiments/deep_audio_visual/requirements.txt`.

## Validation

Before opening a pull request, run:

```bash
python -m compileall -q src
python -m unittest discover -s tests -v
```

If you change notebook code, validate that the notebook remains valid JSON and that referenced files and paths are still correct.

## Pull requests

Include a concise description, motivation, affected components, test commands and results, and documentation updates where setup steps, paths, metrics, or expected outputs change. Do not change reported metrics unless new values come from a documented experiment with its evaluation protocol.
