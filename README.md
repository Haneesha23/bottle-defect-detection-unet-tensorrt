# Bottle Defect Detection using U-Net and TensorRT
## Project Overview

This project performs bottle defect detection using a U-Net based semantic segmentation model. The model was trained using a modified MVTec AD Bottle dataset and deployed on an NVIDIA Jetson Orin NX platform using TensorRT for optimized inference.

## Dataset

Dataset Source: MVTec AD Bottle Dataset

The original MVTec AD training dataset contains only good samples. To enable supervised segmentation training, defective samples from the testing dataset were copied into the training dataset.

## Training Dataset
Good Images: 209
Broken Small Defects: 44
Broken Large Defects: 40
Contamination Defects: 42
Testing Dataset
Test Images: 83
Ground Truth Masks: 63

## Model Architecture
Model: U-Net
Framework: PyTorch
Implementation: Custom U-Net (models/unet.py)
Task: Semantic Segmentation
Input Size: 256 × 256
Output: Binary Defect Mask

## Why U-Net?
Pixel-level defect localization
Segmentation instead of image classification
Precise identification of defect regions

## Training Configuration
Epochs: 80
Batch Size: 4
Learning Rate: 0.001
Optimizer: Adam
Loss Function: BCEWithLogitsLoss
Training Platform: Linux GPU System

## Evaluation Results
Metric	         Value
Precision	96.92%
Recall	        100.00%
Accuracy	97.59%
F1-Score	98.44%
## Confusion Matrix
TP: 63
FP: 2
FN: 0
TN: 18

Training loss reduced from approximately 0.25 to 0.01 over 80 epochs.

## Generated outputs:

outputs/loss_graph.png

## Deployment Pipeline
Dataset Preparation
        ↓
U-Net Training
        ↓
PyTorch Validation
        ↓
ONNX Export
        ↓
ONNX Verification
        ↓
TensorRT Engine Generation
        ↓
Jetson Deployment
        ↓
TensorRT Inference Validation

## Model Files
final_unet_model.pth – Trained PyTorch Model
final_unet_model.onnx – Exported ONNX Model
final_unet_model.engine – TensorRT Engine

## Jetson Deployment

Hardware

NVIDIA Jetson Orin NX Engineering Reference Developer Kit

Tensor Shapes

Input: (1, 3, 256, 256)
Output: (1, 1, 256, 256)

TensorRT inference was successfully validated using both dataset images and external bottle images.

## Project Structure
haneesha/
├── bottle/
├── models/
│   ├── unet.py
│   ├── model_full_dataset.pth
│   ├── final_unet_model.pth
│   └── final_unet_model.onnx
├── outputs/
│   ├── loss_graph.png
│   └── prediction_result.png
├── train.py
├── predict.py
├── evaluate.py
├── imagewise_evaluate.py
├── export_onnx.py
├── verify_onnx.py
└── create_good_masks.py

# Current Status
## Completed
Dataset Preparation
U-Net Training
Model Evaluation
ONNX Export
ONNX Verification
TensorRT Conversion
Jetson Deployment
Static Image Inference
External Image Testing
## Pending
Camera Integration
Real-Time Defect Detection

# Technologies Used
Python
PyTorch
OpenCV
NumPy
ONNX
TensorRT
NVIDIA Jetson Orin NX
MVTec AD Dataset