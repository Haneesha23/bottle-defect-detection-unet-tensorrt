import os
import cv2
import torch
import numpy as np

from models.unet import UNet


# ---------------- LOAD MODEL ----------------

model = UNet()

model.load_state_dict(
    torch.load(
        "models/model_full_dataset.pth",
        map_location=torch.device("cpu"),
        weights_only=True
    )
)

model.eval()


# ---------------- TEST CATEGORIES ----------------

test_folders = [
    "broken_large",
    "broken_small",
    "contamination"
]


# ---------------- METRIC VARIABLES ----------------

total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0

ious = []
dices = []


# ---------------- EVALUATION LOOP ----------------

for folder in test_folders:

    test_dir = os.path.join(
        "bottle/test",
        folder
    )

    gt_dir = os.path.join(
        "bottle/ground_truth",
        folder
    )

    image_files = sorted([
        file for file in os.listdir(test_dir)
        if file.endswith(".png")
    ])


    for image_file in image_files:

        image_path = os.path.join(
            test_dir,
            image_file
        )

        gt_mask_path = os.path.join(
            gt_dir,
            image_file.replace(
                ".png",
                "_mask.png"
            )
        )


        # ---------------- LOAD IMAGE ----------------

        original_image = cv2.imread(image_path)

        image = cv2.cvtColor(
            original_image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (256, 256)
        )

        image = image / 255.0

        image = np.transpose(
            image,
            (2, 0, 1)
        )

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        image = image.unsqueeze(0)


        # ---------------- MODEL PREDICTION ----------------

        with torch.no_grad():

            prediction = model(image)

            prediction = torch.sigmoid(prediction)

            prediction = prediction.squeeze().numpy()


        prediction_mask = (
            prediction > 0.5
        ).astype(np.uint8)


        # ---------------- LOAD GROUND TRUTH ----------------

        gt_mask = cv2.imread(
            gt_mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        gt_mask = cv2.resize(
            gt_mask,
            (256, 256)
        )

        gt_mask = (
            gt_mask > 127
        ).astype(np.uint8)


        # ---------------- CONFUSION MATRIX ----------------

        tp = np.sum(
            (prediction_mask == 1) &
            (gt_mask == 1)
        )

        fp = np.sum(
            (prediction_mask == 1) &
            (gt_mask == 0)
        )

        fn = np.sum(
            (prediction_mask == 0) &
            (gt_mask == 1)
        )

        tn = np.sum(
            (prediction_mask == 0) &
            (gt_mask == 0)
        )


        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn


        # ---------------- IoU ----------------

        intersection = tp

        union = tp + fp + fn

        if union > 0:

            iou = intersection / union

            ious.append(iou)


        # ---------------- DICE SCORE ----------------

        dice_denominator = (
            (2 * tp) + fp + fn
        )

        if dice_denominator > 0:

            dice = (
                2 * tp
            ) / dice_denominator

            dices.append(dice)


# ---------------- FINAL METRICS ----------------

average_iou = np.mean(ious)

average_dice = np.mean(dices)

precision = total_tp / (
    total_tp + total_fp + 1e-8
)

recall = total_tp / (
    total_tp + total_fn + 1e-8
)

accuracy = (
    total_tp + total_tn
) / (
    total_tp +
    total_tn +
    total_fp +
    total_fn
)


# ---------------- PRINT RESULTS ----------------

print("\n===== FINAL EVALUATION RESULTS =====\n")

print(f"Average IoU: {average_iou * 100:.2f}%")

print(f"Average Dice Score: {average_dice * 100:.2f}%")

print(f"Precision: {precision * 100:.2f}%")

print(f"Recall: {recall * 100:.2f}%")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(f"TP: {total_tp}")

print(f"FP: {total_fp}")

print(f"FN: {total_fn}")

print(f"TN: {total_tn}")