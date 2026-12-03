# Edge-Oriented Lightweight Detection and Counting of the Pine Processionary Moth (*Thaumetopoea pityocampa*)

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP16%20Optimized-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![YOLO26](https://img.shields.io/badge/Model-YOLO26n%20(4.97%20MB)-00FFFF)](https://docs.ultralytics.com/models/yolo26)
[![Flask](https://img.shields.io/badge/Prototype-Flask%20%2B%20ReportLab-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Institution](https://img.shields.io/badge/UMP%20Oujda-FSA%20Nador%20(MIATE)-1E6B3B)](#academic-context--credits)
[![Host Company](https://img.shields.io/badge/Harmony%20Technology-Computer%20Vision%20Division-F5B800)](#academic-context--credits)

> **Master's Thesis (PFE) | Master in Artificial Intelligence and Emerging Technologies (MIATE)**  
> **Faculty of Applied Sciences, Nador - Mohammed Premier University, Oujda**  
> **Conducted at Harmony Technology (Rabat, Morocco) in collaboration with the Agence Nationale des Eaux et Forêts (ANEF)**

---

## Table of Contents

- [1. Project Overview & Motivation](#1-project-overview--motivation)
- [2. System Architecture & Edge Event Logic](#2-system-architecture--edge-event-logic)
- [3. Dataset Engineering & Synthetic Stress-Test Benchmark](#3-dataset-engineering--synthetic-stress-test-benchmark)
  - [3.1 Six-Step Real Dataset Construction Pipeline](#31-six-step-real-dataset-construction-pipeline)
  - [3.2 Dataset Split Composition & Distributional Characteristics](#32-dataset-split-composition--distributional-characteristics)
  - [3.3 Synthetic Out-of-Distribution (OOD) Stress-Test Benchmark](#33-synthetic-out-of-distribution-ood-stress-test-benchmark)
- [4. Experimental Methodology](#4-experimental-methodology)
- [5. Experimental Results & Model Selection](#5-experimental-results--model-selection)
  - [5.1 Detection Accuracy Across Seven Architectures](#51-detection-accuracy-across-seven-architectures)
  - [5.2 Operational Counting & Empty-Trap False Positive Control](#52-operational-counting--empty-trap-false-positive-control)
  - [5.3 Hardware Efficiency & Computational Complexity](#53-hardware-efficiency--computational-complexity)
  - [5.4 Synthetic Stress-Test Robustness](#54-synthetic-stress-test-robustness)
  - [5.5 Final Architecture Selection: YOLO26n vs. D-FINE-N](#55-final-architecture-selection-yolo26n-vs-d-finen)
  - [5.6 Error Analysis & Optical Scale Thresholds](#56-error-analysis--optical-scale-thresholds)
- [6. Post-Training Optimization & Quantization](#6-post-training-optimization--quantization)
- [7. Prototype Web Application](#7-prototype-web-application)
- [8. Repository Structure & Reproducibility](#8-repository-structure--reproducibility)
- [9. Limitations & Future Perspectives](#9-limitations--future-perspectives)
- [10. Academic Context & Citation](#10-academic-context--citation)

---

## 1. Project Overview & Motivation

The **Pine Processionary Moth (*Thaumetopoea pityocampa*, Lepidoptera: Notodontidae)** is one of the most destructive defoliating forest pests across Morocco and the Mediterranean basin, attacking pine stands (*Pinus halepensis*, *Pinus pinaster*) and high-elevation Atlas cedar (*Cedrus atlantica*). Beyond severe silvicultural damage and tree mortality, third-instar and older larvae carry urticating setae that become airborne and cause dermatitis, conjunctivitis, and respiratory distress in forest workers, local residents, and livestock. Climate warming is accelerating range expansion toward higher elevations and latitudes, making high-resolution surveillance an urgent forestry and public health priority.

### The Operational Bottleneck
Currently, the **Moroccan National Agency for Water and Forests (ANEF)** monitors adult male emergence during summer using networks of pheromone-baited traps (adhesive sticky plates and funnel traps). Technicians travel across dispersed mountainous stands to manually inspect traps, count moths, and service capture surfaces. Manual monitoring suffers from:
- **High logistical cost** across remote forest sites.
- **Coarse temporal resolution** (long intervals between visits can mask the onset of seasonal flight peaks).
- **Observer bias** and specimen degradation over time.

### Objective & Scope
Developed during a six-month final-year internship in the **Computer Vision Division at Harmony Technology (Rabat)**, this repository implements and benchmarks the end-to-end **Edge AI computer vision pipeline** required to automate adult *T. pityocampa* detection and counting directly inside autonomous, battery/solar-powered camera traps:
- **Curated Domain Dataset**: Built a deduplicated, quality-audited corpus of **4,710 real images** (`4,426` bounding boxes + `399` intentional negative images) from GBIF and IP102.
- **Synthetic OOD Benchmark**: Designed a **4,600-image synthetic stress-test suite** (`23` sub-benchmarks) to evaluate small object scale, dense trap crowding, pairwise occlusion, empty trap surfaces, and look-alike distractor species.
- **Multi-Family Architecture Benchmark**: Trained and compared **7 lightweight detectors** across three model families (**YOLO26**, **D-FINE**, and **EfficientDet**) under a unified protocol measuring localization precision, counting error, background rejection, and hardware efficiency.
- **Post-Training Optimization**: Exported and benchmarked **ONNX FP32**, **ONNX FP16**, **Static INT8**, and **Dynamic INT8** variants, selecting **ONNX FP16 (4.97 MB)** for deployment with zero accuracy loss.
- **End-to-End Prototype Application**: Integrated the optimized detector into a **Flask + ONNX Runtime + ReportLab** web application producing bounding-box visualizations, confidence statistics, biological sheets, and automated 5-page PDF diagnostic reports.

---

## 2. System Architecture & Edge Event Logic

Because remote forest traps operate off-grid with strict energy budgets and intermittent cellular/IoT connectivity, continuous video streaming to a cloud server is infeasible. Instead, the system executes **periodic still-image inference directly on the edge device** (e.g., every 30 minutes) and transmits compact event records only when the trap state changes.

```text
+---------------------------------------------------------------------------------------------------+
|                                   AUTONOMOUS EDGE TRAP CYCLE                                      |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [Scheduled Wake-Up] ---> [Camera Capture + Env. Sensors] ---> [Preprocessing: 640x640 Letterbox] |
|     (e.g., 30 min)          (Out-of-scope hardware teams)          (Implemented & Evaluated)      |
|                                                                               |                   |
|                                                                               v                   |
|  [Local Store & Deferred TX] <--- [Record Event: Count, TS, Img] <--- [YOLO26n ONNX FP16 + NMS]   |
|    (Out-of-scope IoT team)           (Triggered only if c_t != c_{t-1})  (conf=0.45/0.50, IoU=0.45)|
|                                                                                                   |
+---------------------------------------------------------------------------------------------------+

....

@mastersthesis{souhail2026pine,
  author       = {Souhail, Sara},
  title        = {Edge-Oriented Lightweight Detection and Counting of the Pine Processionary Moth},
  school       = {Faculty of Applied Sciences, Nador, Mohammed Premier University, Oujda},
  year         = {2026},
  month        = {December},
  type         = {Master's Thesis (MIATE)},
  address      = {Nador, Morocco},
  note         = {Conducted at Harmony Technology, Rabat, in collaboration with ANEF}
}
