# Facial Landmark Model

This directory is intended to contain the dlib 68-point facial landmark predictor used by the facial emotion recognition pipeline.

Expected filename:

`shape_predictor_68_face_landmarks.dat`

The model is stored with Git LFS because of its size. After enabling Git LFS locally, add the file at this path and push it to the repository. Do not commit the compressed archive in place of the extracted `.dat` file.

**Usage:** the facial landmark extraction code must load this file from a configurable path. The repository documentation will be updated with the exact setup command after the source code is reviewed.

**Redistribution:** confirm the model's original license and dataset terms before distributing the binary publicly. If redistribution is not permitted, document the official download procedure instead of committing the model.
