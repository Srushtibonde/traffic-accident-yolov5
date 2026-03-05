# Traffic Accident Severity Analysis | YOLOv5 on BDD100K

> Implementing YOLOv5 on the BDD100K dataset to analyse how autonomous vehicles generate, process, and interpret large-scale visual data for traffic accident scenarios — with a focus on AI transparency, data governance, and privacy-by-design.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Setup & Installation](#setup--installation)
- [Running the Pipeline](#running-the-pipeline)
- [Pipeline Stages](#pipeline-stages)
- [AI Governance Framework](#ai-governance-framework)
- [References](#references)

---

## Project Overview

Autonomous vehicles continuously generate terabytes of visual data through onboard cameras and LiDAR sensors. This project investigates:

1. **How YOLOv5 detects and classifies traffic objects** (pedestrians, vehicles, cyclists) in diverse driving conditions
2. **How detection performance varies** across weather, lighting, and scene types — revealing potential safety risks
3. **What data governance frameworks** are needed to ensure responsible AV data collection
4. **How privacy-by-design principles** can be embedded into AV vision systems

We use the **BDD100K dataset** from UC Berkeley — one of the largest and most diverse driving datasets in the world, containing 100,000 annotated driving images across day/night, clear/rainy/foggy/snowy conditions.

---

## Key Results

- YOLOv5s achieves strongest detection on **daytime, clear weather** scenes
- Detection rate drops significantly in **night** and **foggy** conditions — a critical safety gap
- **Pedestrians and motorcyclists** have the lowest per-class F1 scores — highest accident risk categories
- Privacy risk matrix identifies **GPS tracking** and **face recognition** as highest-risk AV data streams
- Responsible AI scorecard reveals **explainability** and **fairness** as priority improvement areas

---

## Repository Structure

```
traffic-accident-yolov5/
│
├── src/
│   ├── 01_data_ingestion.py       # BDD100K sample generation & preparation
│   ├── 02_yolov5_detection.py     # YOLOv5 inference & evaluation
│   ├── 03_accident_analysis.py    # Risk analysis & scene condition profiling
│   └── 04_ai_governance.py        # Transparency, bias, privacy framework
│
├── data/
│   ├── raw/                       # BDD100K images & labels (see Data Setup)
│   └── processed/                 # Annotations & detection results (auto-generated)
│
├── outputs/
│   ├── figures/                   # All visualisations
│   ├── detections/                # Per-image detection outputs
│   └── reports/                   # Metrics & governance reports
│
├── models/                        # YOLOv5 weights (downloaded separately)
├── docs/
├── run_pipeline.py                # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## Dataset

| Property | Detail |
|---|---|
| **Name** | BDD100K |
| **Publisher** | UC Berkeley DeepDrive |
| **Size** | 100,000 images (~6GB) |
| **Conditions** | Day/night, clear/rainy/foggy/snowy, urban/highway |
| **Annotations** | Object detection, lane detection, drivable area |
| **License** | [BDD100K License](https://doc.bdd100k.com/license.html) |
| **Download** | [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu/) |

### Data Setup (Full Dataset)
1. Register at [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu/)
2. Download `bdd100k_images_100k.zip` and `bdd100k_labels_release.zip`
3. Extract into `data/raw/images/` and `data/raw/labels/`
4. Run `python run_pipeline.py`

### Quick Start (Synthetic Sample)
If you don't have BDD100K, the pipeline automatically generates a realistic synthetic sample:
```bash
python run_pipeline.py
```

---

## Setup & Installation

```bash
git clone https://github.com/YOUR_USERNAME/traffic-accident-yolov5.git
cd traffic-accident-yolov5

python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
```

---

## Running the Pipeline

```bash
# Full pipeline
python run_pipeline.py

# Single stage
python run_pipeline.py --only 2

# Resume from stage 3
python run_pipeline.py --from 3
```

---

## Pipeline Stages

### Stage 1 – Data Ingestion
Prepares BDD100K sample with scene metadata (time of day, weather, scene type) and YOLO-format annotations. Computes accident risk scores from scene conditions.

### Stage 2 – YOLOv5 Detection
Runs YOLOv5s inference across all images. Evaluates per-class precision, recall, and F1. Visualises sample detections with bounding boxes and confidence scores.

### Stage 3 – Accident Analysis
Analyses detection patterns across conditions. Produces risk heatmaps, co-occurrence plots, and performance-by-condition charts.

### Stage 4 – AI Governance
Bias analysis across scene conditions. Privacy risk matrix. Data governance framework diagram. Responsible AI scorecard against EU AI Act / GDPR / ISO 26262.

---

## AI Governance Framework

This project evaluates YOLOv5 against six responsible AI principles:

| Principle | Implementation |
|---|---|
| **Data Minimisation** | Bounding boxes only; raw pixels discarded post-inference |
| **Purpose Limitation** | Collision avoidance only; no secondary profiling |
| **Transparency** | Model card + bias audit published |
| **Fairness** | Performance audited across weather, time, scene type |
| **Accountability** | Role-based access; full audit trail |
| **Regulatory Alignment** | EU AI Act Annex III, GDPR Art. 25, ISO 26262 |

---

## References

1. Yu et al. (2020). *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*. CVPR 2020.
2. Redmon & Farhadi (2018). *YOLOv3: An Incremental Improvement*. arXiv:1804.02767.
3. Jocher et al. (2021). *YOLOv5*. Ultralytics. https://github.com/ultralytics/yolov5
4. EU AI Act (2024). Regulation on Artificial Intelligence. European Parliament.
5. ICO (2021). *Privacy by Design and Data Protection by Default*.
6. ISO 26262 (2018). *Road Vehicles – Functional Safety*.

---

## License

MIT License — see [LICENSE](LICENSE)

---

*Built as part of a portfolio demonstrating computer vision, responsible AI, and data governance in safety-critical autonomous systems.*
