# Facial Landmark Model

The facial emotion recognition pipeline expects the dlib 68-point facial landmark predictor at:

`shape_predictor_68_face_landmarks.dat`

The file is tracked with Git LFS. Clone the repository with Git LFS installed, then verify that the downloaded file is the actual model binary rather than a small Git LFS pointer.

**Usage:** the facial landmark extraction code loads this file from this directory. If Git LFS has not downloaded the model, install Git LFS and run:

```bash
git lfs install
git lfs pull
```

**Redistribution:** check the model's original license and dataset terms before sharing or using it commercially. Do not assume that public availability of this repository grants additional rights to the model.
