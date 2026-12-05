# VDGSSHV
## 1. Overview
This repository provides the implementation of a computer vision-based framework for herbal region detection, image registration, difference analysis, and identification.

The proposed framework aims to analyze paired images of herbs in containers, identify corresponding key regions, perform image registration, detect local differences, and identify herb regions. By integrating deep learning-based feature representation, image processing, feature matching, and image classification techniques, the framework enables an automated and systematic analysis of herb images.

The complete processing pipeline is illustrated below.

![Overall framework of the proposed method](framework.png)

## 2. Repository Structure

The repository contains the following Python scripts:

```text
.
├── bigimg_classifiction.py
├── caijian_img_origin.py
├── full_pipeline_time.py
├── swin.py
├── test_relitu_min.py
├── figures/
│   └── framework.png
└── README.md
```

### Description of Main Files

| File | Description |
|---|---|
| `bigimg_classifiction.py` | Implements herb region image identification. It is responsible for identifying herb regions based on the extracted image regions. |
| `caijian_img_origin.py` | Provides the herb and background screening method, which separates relevant herb regions from background areas. |
| `full_pipeline_time.py` | Implements the complete processing pipeline of the proposed framework, integrating the main processing stages and providing the overall workflow. |
| `swin.py` | Defines the Swin Transformer network architecture used for training the herb region identification model. |
| `test_relitu_min.py` | Implements key region detection, including feature heatmap generation and key region localization. |

## 3. Usage

The main entry point for the complete processing workflow is:

```bash
python full_pipeline_time.py
```
