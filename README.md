# 🌿 CSIRO Biomass Estimation: AI-Powered Pasture Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-Apache_2.0-green)

## 📖 Project Overview
This repository contains the solution for the **CSIRO Biomass Estimation** competition hosted on Kaggle. The goal is to estimate pasture biomass (dry matter) from satellite and aerial imagery to assist Australian cattle farmers in managing grazing more sustainably.
![alt text](image.png)
> **Competition Link:** [CSIRO - Estimate Pasture Biomass](https://www.kaggle.com/competitions/csiro-biomass)

## 🎯 Objective
- Predict distinct biomass components: **Green**, **Dead**, **Clover**, **Total**, and **GDM** (Gross Dry Matter).
- Utilize multi-source data including Sentinel-2 satellite imagery and high-resolution aerial photography.
- Achieve high accuracy with limited training samples using robust regression techniques.

## 🚀 Methodology (Solution)
This solution utilizes a **Hybrid Feature Extraction & Ensemble Approach**. Instead of relying on a single model, we extract high-dimensional features using State-of-the-Art (SOTA) vision models and perform regression using machine learning algorithms.

### 1. Feature Extraction
We leverage powerful pre-trained backbones to capture both textural and semantic features from the images:
* **ConvNeXt V2**: Captures fine-grained textural details of the pasture.
* **EfficientNet**: Provides robust feature representations efficiently.
* **SigLIP (Semantic)**: (Experimental) Extracts semantic context from the terrain.

### 2. Regression & Prediction
* Extracted features are flattened and concatenated.
* **Ridge Regression** is used for the final prediction to prevent overfitting on the small dataset.
* **Log-transformation** (`log1p`) is applied to target variables to handle skewed distributions.

## 🛠️ Project Structure