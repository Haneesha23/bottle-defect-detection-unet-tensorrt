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


# ---------------- THRESHOLD ----------------

DEFECT_THRESHOLD = 50


# ---------------- METRICS ----------------

tp = 0
fp = 0
tn = 0
fn = 0


# ---------------- DEFECT CATEGORIES ----------------

defect_folders = [
    "broken_large",
    "broken_small",
    "contamination"
]


# ---------------- EVALUATE DEFECTIVE IMAGES ----------------

for folder in defect_folders:

    test_dir = os.path.join(
        "bottle/test",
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


        # LOAD IMAGE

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


        # MODEL PREDICTION

        with torch.no_grad():

            prediction = model(image)

            prediction = torch.sigmoid(prediction)

            prediction = prediction.squeeze().numpy()


        prediction_mask = (
            prediction > 0.5
        ).astype(np.uint8)


        # COUNT DEFECT PIXELS

        defect_pixels = np.sum(
            prediction_mask
        )


        # IMAGE-WISE DECISION

        if defect_pixels > DEFECT_THRESHOLD:

            tp += 1

        else:

            fn += 1


# ---------------- EVALUATE GOOD IMAGES ----------------

good_dir = "bottle/test/good"


good_images = sorted([
    file for file in os.listdir(good_dir)
    if file.endswith(".png")
])


for image_file in good_images:

    image_path = os.path.join(
        good_dir,
        image_file
    )


    # LOAD IMAGE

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


    # MODEL PREDICTION

    with torch.no_grad():

        prediction = model(image)

        prediction = torch.sigmoid(prediction)

        prediction = prediction.squeeze().numpy()


    prediction_mask = (
        prediction > 0.5
    ).astype(np.uint8)


    # COUNT DEFECT PIXELS

    defect_pixels = np.sum(
        prediction_mask
    )


    # IMAGE-WISE DECISION

    if defect_pixels > DEFECT_THRESHOLD:

        fp += 1

    else:

        tn += 1


# ---------------- FINAL METRICS ----------------

precision = tp / (
    tp + fp + 1e-8
)

recall = tp / (
    tp + fn + 1e-8
)

accuracy = (
    tp + tn
) / (
    tp + tn + fp + fn
)
f1_score = (
    2 * precision * recall
) / (
    precision + recall + 1e-8
)

# ---------------- PRINT RESULTS ----------------

print("\n===== IMAGE-WISE EVALUATION =====\n")

print(f"Precision: {precision * 100:.2f}%")

print(f"Recall: {recall * 100:.2f}%")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(f"F1-Score: {f1_score * 100:.2f}%")

print(f"TP: {tp}")

print(f"FP: {fp}")

print(f"FN: {fn}")

print(f"TN: {tn}")