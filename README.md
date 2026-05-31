# Photo Scraper & Face Recognition Pipeline

> **Personal project — not intended to be reproduced.**
> This project targets a specific private website requiring authentication. Credentials, reference embeddings, and the target URL have been removed from this repository. The code is shared for reference only.
> Also used as a hands-on exploration of AWS (S3, IAM, SageMaker, EC2).

## Overview

Automated pipeline that scrapes thumbnails photos from a private event photo website, detects and compares faces against a reference embedding of a target individual using InsightFace, and saves only the photos where the target individual appears.


## Stack

| Component | Technology |
|---|---|
| Scraping | Python, Requests, BeautifulSoup |
| Storage | AWS S3, Local Machine |
| Face detection & recognition | InsightFace buffalo_l (ONNX) |
| Similarity metric | Cosine similarity |
| Compute | AWS SageMaker (ml.g4dn.xlarge GPU) |
| Metadata | Pandas DataFrame |


## Model — InsightFace buffalo_l

buffalo_l is a multi-task face analysis model pack from InsightFace. It ships with five ONNX models:

| Model file | Task | Used |
|---|---|---|
| `det_10g.onnx` | Face detection (SCRFD dev by Insightface team use CNN architecture) | ✅ |
| `w600k_r50.onnx` | Face recognition (ResNet-50 backbone / train on WebFace600K~600k identités, ~42M images) | ✅ |
| `1k3d68.onnx` | 3D landmark (68 points) | ❌ |
| `2d106det.onnx` | 2D landmark (106 points) | ❌ |
| `genderage.onnx` | Gender & age estimation | ❌ |

Only detection and recognition are loaded (`allowed_modules=['detection', 'recognition']`). The landmark and gender/age models are ignored to reduce memory and inference time.

## Why InsightFace — buffalo_l

InsightFace is one of the most widely used and state-of-the-art open-source face analysis libraries, consistently ranking at the top of benchmarks like LFW and IJB-C. It ships detection and recognition as a collection of optimized ONNX models with native CUDA support, giving full pipeline control without the black-box overhead of wrappers like DeepFace. buffalo_l specifically hits the right trade-off: SCRFD-10GF for robust detection and a ResNet-50 ArcFace backbone (WebFace600K) for accurate 512-dim embeddings, accurate enough for event crowd photos without the inference cost of the heavier antelopev2.


## Why AWS

AWS is used here as an opportunity to explore and learn its services: S3 for storage, SageMaker for managed GPU compute, IAM for access control, and boto3 as the Python SDK.

Also Running face recognition on ~75,000 images requires a GPU. On CPU alone it would take well over 10 hours. Since I don't own a GPU machine, this project runs the inference pipeline on AWS SageMaker (ml.g4dn.xlarge, NVIDIA T4) which brings runtime down to ~1-2 hours at a cost of roughly $1.50 per run(effectively free thanks to the $200 AWS free tier credit on new accounts).



## Project Structure

```
photo_scrapping/
├── scrapper_aws.py         # Local scraper → uploads images & metadata to S3
├──compute_ref_embedding.py # Compute embedding of the target individual
├── pipeline.py             # Face recognition pipeline (runs on AWS)
├── FaceRecognizer.py       # InsightFace buffalo_l wrapper class
└── save_matches.py         # saved the full images where the target individual is detected
```

## How It Works

**1. Reference embedding**
A mean face embedding is computed from a set of reference selfies using InsightFace buffalo_l. This embedding represents my face and is stored on S3.

**2. Scraping**
`scrapper_aws.py` authenticates to the target website via a session cookie, scrapes all album pages, downloads photo thumbnails, and uploads them directly to S3 along with a metadata CSV.

**3. Face recognition**
`pipeline.py` runs on AWS(can be run on local machine too), loads the reference embedding and metadata, and for each image runs InsightFace detection + cosine similarity comparison against the reference. Photos where I appear (distance < 0.30) are collected into a results DataFrame.

**4. Saving matches**
`save_matches.py` takes the results DataFrame and downloads the full-resolution images for every match. Results are saved either locally, organized as `group_name/album_date_album_name/title.jpg`, or back to S3 under `matches/group_name/album_date_album_name/title.jpg`.


## Notes

- The target website URL and session cookie have been removed
- The reference embedding (`.npy`) is not included
- Reference selfies are not included
- AWS credentials are not included
- Cosine distance threshold: `0.30` (adjustable)



## References

* InsightFace. An open source 2D&3D deep face analysis library. [github](https://github.com/deepinsight/insightface)