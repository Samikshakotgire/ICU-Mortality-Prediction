# RealMIP: MIMIC-IV ICU Mortality Prediction

**Course:** BM5233 - Accident & Emergency Informatics  
**Instructor:** Dr. Nagarajan Ganapathy  
**Team Members:** Samiksha (BM22BTECH11018) & Joel  

## Overview
This project implements the RealMIP architecture (Diffusion Imputer + LSTM) for continuous real-time ICU mortality prediction, updated specifically for the **MIMIC-IV (v3.1)** dataset. 

The pipeline handles:
1. Hourly physiological time-series extraction from MIMIC-IV `csv.gz` files.
2. End-to-end imputation of missing clinical values using a Denoising Diffusion Probabilistic Model (DDPM).
3. Mortality risk prediction using a temporal-attention LSTM.

## Requirements
Please ensure you have Python 3.8+ installed. Install the requirements using:
```bash
pip install -r requirements.txt
```

## Dataset Preparation & Instructions

### 1. MIMIC-III Reimplementation (`realmip_mimic3.py`)

This script trains the RealMIP architecture (Diffusion Imputer + LSTM Predictor) end-to-end on the MIMIC-III dataset.

**Data Preparation:**
You need the MIMIC-III Clinical Database (v1.4) CSV files. The script specifically looks for `ADMISSIONS.csv`, `ICUSTAYS.csv`, `PATIENTS.csv`, and `CHARTEVENTS.csv`. It supports both flat folder structures and nested folder structures (e.g., `ADMISSIONS.csv/ADMISSIONS.csv`).

**Usage:**
Run the script from your terminal, passing the path to your MIMIC-III dataset directory:
```bash
python realmip_mimic3.py --data_dir "/path/to/mimic-iii-clinical-database-1.4"
```

**Outputs:**
- Prints training progression over configured epochs.
- Evaluates the final best model on the hold-out test set.
- Saves the joint trained model state dictionary as `realmip_best.pt`.

---

### 2. MIMIC-IV Reimplementation (`realmip_mimic4.py`)

This script adapts the RealMIP architecture for the newer MIMIC-IV (v3.1) dataset. 

**Data Preparation:**
You need the MIMIC-IV (v3.1) dataset. The script expects the standard MIMIC-IV directory structure containing the `hosp` and `icu` modules. It supports both compressed (`.csv.gz`) and uncompressed (`.csv`) files:
```text
mimic-iv-3.1/
├── hosp/
│   ├── admissions.csv.gz
│   ├── patients.csv.gz
├── icu/
│   ├── icustays.csv.gz
│   ├── chartevents.csv.gz
```

**Usage:**
Run the script from your terminal, pointing `--data_dir` to the parent directory that contains the `hosp` and `icu` folders:
```bash
python realmip_mimic4.py --data_dir "/path/to/mimic-iv-3.1"
```

**Outputs:**
- Prints training progression over configured epochs.
- Evaluates the final best model on the hold-out test set.
- Separates and saves the decoupled model weights as `imputer_best.pt` and `predictor_best.pt`.