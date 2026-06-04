# Bottle Defect Detection using U-Net and TensorRT

## Project Overview

This project performs bottle defect detection using a U-Net based semantic segmentation model. The model was trained using a modified MVTec AD Bottle dataset and deployed on an NVIDIA Jetson Orin NX platform using TensorRT for optimized inference.

## Dataset

Dataset Source: MVTec AD Bottle Dataset

The original MVTec AD training dataset contains only good samples. To enable supervised segmentation training, defective samples from the testing dataset were copied into the training dataset.

## Training Dataset

Category| Count
Good Images| 209
Broken Small Defects| 44
Broken Large Defects| 40
Contamination Defects| 42

## Testing Dataset

Category| Count
Test Images| 83
Ground Truth Masks| 63

## Model Architecture
 
- Model: U-Net
- Framework: PyTorch
- Implementation: Custom U-Net ("unet.py")
- Task: Semantic Segmentation
- Input Size: 256 × 256
- Output: Binary Defect Mask

## Why U-Net?

- Pixel-level defect localization
- Segmentation instead of image classification
- Precise identification of defect regions

## Training Configuration

Parameter| Value
Epochs| 80
Batch Size| 4
Learning Rate| 0.001
Optimizer| Adam
Loss Function| BCEWithLogitsLoss
Training Platform| Linux GPU System

## Evaluation Results

Metric| Value
Precision| 96.92%
Recall| 100.00%
Accuracy| 97.59%
F1-Score| 98.44%

## Confusion Matrix

Metric| Value
TP    |     63
FP    |      2
FN    |      0
TN    |     18

Training loss reduced from approximately 0.25 to 0.01 over 80 epochs.

Generated Outputs

- "loss_graph.png"
- "prediction_result.png"


## Project Workflow

Dataset Preparation
        ↓
U-Net Training
        ↓
PyTorch Evaluation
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


## Stage-wise Results

Stage| Result
Dataset Preparation| Modified MVTec Bottle dataset prepared
U-Net Training| Training loss reduced from ~0.25 to ~0.01
Model Evaluation| Accuracy: 97.59%, Precision: 96.92%, Recall: 100%, F1: 98.44%
ONNX Export| Successfully exported to ONNX format
ONNX Verification| ONNX output successfully verified
TensorRT Conversion| TensorRT engine generated successfully
Jetson Deployment| Successfully deployed on NVIDIA Jetson Orin NX
TensorRT Inference| Inference executed successfully on Jetson
TensorRT Inference Time| ~0.83 seconds per image


## Reproducing the Results

1. Train the U-Net Model

python train.py

This trains the U-Net model and generates the trained PyTorch model.

2. Evaluate the Model

python evaluate.py

Generates segmentation evaluation results.

3. Perform Image-wise Evaluation

python imagewise_evaluate.py

Calculates image-level performance metrics such as Accuracy, Precision, Recall and F1 Score.

4. Export the Model to ONNX

python export_onnx.py

Converts the trained PyTorch model into ONNX format.

5. Verify ONNX Conversion

python verify_onnx.py

Verifies that the ONNX model produces valid outputs.

6. Generate TensorRT Engine

Convert the ONNX model into a TensorRT engine on the NVIDIA Jetson Orin NX platform.

7. Run TensorRT Inference

Run inference using the generated TensorRT engine on Jetson and validate the output.

## Model Files

File| Description
final_unet_model.pth| Trained PyTorch model
final_unet_model.onnx| Exported ONNX model
final_unet_model.engine| TensorRT optimized model

## File Description

1. train.py

Used for training the U-Net model on the prepared bottle defect dataset. The trained model weights are saved after training completion.

2. evaluate.py

Evaluates the segmentation performance of the trained model on the test dataset and generates performance metrics.

3. imagewise_evaluate.py

Performs image-level evaluation and computes metrics such as Accuracy, Precision, Recall, and F1 Score.

4. predict.py

Loads the trained PyTorch model and generates defect predictions for input images. The prediction output is saved as an image.

5. compare_results.py

Used to compare the original image, ground truth mask, and predicted mask for visual verification of model performance.

6. create_good_masks.py

Generates empty masks for good images so that all training samples have corresponding mask files.

7. export_onnx.py

Converts the trained PyTorch model (.pth) into ONNX format for deployment.

8. verify_onnx.py

Verifies the exported ONNX model and ensures that the conversion was successful.

9. unet.py

Contains the implementation of the U-Net architecture used for semantic segmentation.

10. final_unet_model.pth

Final trained PyTorch model used for evaluation and ONNX export.

11. final_unet_model.onnx

ONNX version of the trained U-Net model used for TensorRT conversion.

12. final_unet_model.engine

TensorRT optimized engine generated from the ONNX model and deployed on NVIDIA Jetson Orin NX.

13. model_full_dataset.pth

Intermediate trained model generated during experimentation and training.

14. loss_graph.png

Training loss curve showing loss reduction during model training.

15. prediction_result.png

Sample prediction output generated by the trained model.


## Jetson Deployment

Hardware

NVIDIA Jetson Orin NX Engineering Reference Developer Kit

Tensor Shapes

- Input: "(1, 3, 256, 256)"
- Output: "(1, 1, 256, 256)"

TensorRT Performance

- TensorRT Engine: "final_unet_model.engine"
- TensorRT Inference Time: ~0.83 seconds per image

Deployment Note

Model evaluation metrics were generated using the PyTorch implementation on the training workstation. TensorRT deployment was validated separately on NVIDIA Jetson Orin NX through inference execution.


## Current Status

Completed

- Dataset Preparation
- U-Net Training
- Model Evaluation
- ONNX Export
- ONNX Verification
- TensorRT Conversion
- Jetson Deployment
- Static Image Inference
- External Image Testing

Pending

- Full TensorRT Evaluation on Complete Test Dataset
- Performance Benchmarking on Jetson
- Camera Integration
- Real-Time Defect Detection


## Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- ONNX
- TensorRT
- NVIDIA Jetson Orin NX
- MVTec AD Bottle Dataset
