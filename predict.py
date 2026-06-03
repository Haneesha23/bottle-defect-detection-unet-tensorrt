import cv2
import torch
import numpy as np
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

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


# ---------------- IMAGE PATHS ----------------

test_image_path = "bottle/test/broken_large/000.png"

ground_truth_path = "bottle/ground_truth/broken_large/000_mask.png"


# ---------------- LOAD ORIGINAL IMAGE ----------------

original_image = cv2.imread(test_image_path)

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

ground_truth_mask = cv2.imread(
    ground_truth_path,
    cv2.IMREAD_GRAYSCALE
)

ground_truth_mask = cv2.resize(
    ground_truth_mask,
    (256, 256)
)


# ---------------- VISUALIZATION ----------------

plt.figure(figsize=(15, 5))


# ORIGINAL IMAGE

plt.subplot(1, 3, 1)

plt.title("Original Image")

plt.imshow(
    cv2.cvtColor(
        original_image,
        cv2.COLOR_BGR2RGB
    )
)

plt.axis("off")


# GROUND TRUTH MASK

plt.subplot(1, 3, 2)

plt.title("Ground Truth Mask")

plt.imshow(
    ground_truth_mask,
    cmap="gray"
)

plt.axis("off")


# PREDICTED MASK

plt.subplot(1, 3, 3)

plt.title("Predicted Mask")

plt.imshow(
    prediction_mask,
    cmap="gray"
)

plt.axis("off")


# ---------------- SAVE OUTPUT ----------------

plt.tight_layout()

plt.savefig(
    "outputs/prediction_result.png",
    dpi=300
)

print("Prediction completed successfully")
print("Saved: outputs/prediction_result.png")