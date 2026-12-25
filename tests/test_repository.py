"""Lightweight checks for files required by the documented project workflow."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RepositoryStructureTests(unittest.TestCase):
    def test_required_project_assets_exist(self):
        required = [
            "README.md", "requirements.txt", "data/mean.csv",
            "data/feature-matrices/Task3_data.mat",
            "data/feature-matrices/lab2_data.mat",
            "data/feature-matrices/lab3_data.mat",
            "docs/images/example_img.jpg",
            "models/face-landmarks/shape_predictor_68_face_landmarks.dat",
            "src/classical/face_lib.py", "src/classical/f0_lib.py",
            "src/deep_learning/av_emotion.py", "src/deep_learning/train.py",
            "experiments/deep_audio_visual/requirements.txt",
            "experiments/deep_audio_visual/scripts/run.sh",
            "docs/deep-audio-visual-supercomputer-run.md",
        ]
        for relative_path in required:
            with self.subTest(path=relative_path):
                self.assertTrue((ROOT / relative_path).exists())

    def test_notebooks_are_valid_json(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 3)
        for notebook in notebooks:
            with self.subTest(notebook=notebook.name):
                content = json.loads(notebook.read_text(encoding="utf-8"))
                self.assertIn("cells", content)
                self.assertGreater(len(content["cells"]), 0)


if __name__ == "__main__":
    unittest.main()
