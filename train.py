import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader

from models.unet import UNet


class BottleDataset(Dataset):

    def __init__(self, image_paths, mask_paths):

        self.image_paths = image_paths

        self.mask_paths = mask_paths

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, index):

        image = cv2.imread(
            self.image_paths[index]
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mask = cv2.imread(
            self.mask_paths[index],
            cv2.IMREAD_GRAYSCALE
        )


        # ---------------- RESIZE ----------------

        image = cv2.resize(
            image,
            (256, 256)
        )

        mask = cv2.resize(
            mask,
            (256, 256)
        )


        # ---------------- SIMPLE AUGMENTATION ----------------

        # Horizontal Flip

        if np.random.rand() > 0.5:

            image = cv2.flip(image, 1)

            mask = cv2.flip(mask, 1)


        # Small Rotation

        angle = np.random.uniform(-10, 10)

        center = (128, 128)

        rotation_matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        image = cv2.warpAffine(
            image,
            rotation_matrix,
            (256, 256)
        )

        mask = cv2.warpAffine(
            mask,
            rotation_matrix,
            (256, 256)
        )


        # ---------------- NORMALIZATION ----------------

        image = image / 255.0

        mask = mask / 255.0


        # ---------------- TENSOR CONVERSION ----------------

        image = np.transpose(
            image,
            (2, 0, 1)
        )

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        mask = torch.tensor(
            mask,
            dtype=torch.float32
        )

        mask = mask.unsqueeze(0)


        return image, mask



all_image_paths = []

all_mask_paths = []


# ---------------- GOOD IMAGES ----------------

good_image_dir = "bottle/train/good"

good_mask_dir = "bottle/train/good_masks"


good_images = sorted([
    file for file in os.listdir(good_image_dir)
    if file.endswith(".png")
])

good_masks = sorted([
    file for file in os.listdir(good_mask_dir)
    if file.endswith("_mask.png")
])


for image_file, mask_file in zip(good_images, good_masks):

    all_image_paths.append(
        os.path.join(good_image_dir, image_file)
    )

    all_mask_paths.append(
        os.path.join(good_mask_dir, mask_file)
    )



# ---------------- BAD IMAGES ----------------

bad_folders = [
    "broken_large",
    "broken_small",
    "contamination"
]


for folder in bad_folders:

    bad_dir = os.path.join(
        "bottle/train/bad",
        folder
    )

    files = sorted(os.listdir(bad_dir))


    image_files = sorted([
        file for file in files
        if file.endswith(".png")
        and "_mask" not in file
    ])


    for image_file in image_files:

        mask_file = image_file.replace(
            ".png",
            "_mask.png"
        )


        image_path = os.path.join(
            bad_dir,
            image_file
        )

        mask_path = os.path.join(
            bad_dir,
            mask_file
        )


        if os.path.exists(image_path) and os.path.exists(mask_path):

            all_image_paths.append(image_path)

            all_mask_paths.append(mask_path)



dataset = BottleDataset(
    all_image_paths,
    all_mask_paths
)


print("Total Training Samples:", len(dataset))


dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)


print("DataLoader created successfully")


model = UNet()


criterion = nn.BCEWithLogitsLoss()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


epochs = 80


loss_history = []


for epoch in range(epochs):

    total_loss = 0

    for images, masks in dataloader:

        predictions = model(images)

        loss = criterion(
            predictions,
            masks
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


    average_loss = total_loss / len(dataloader)


    print(
        f"Epoch {epoch+1}, Loss: {average_loss}"
    )


    loss_history.append(average_loss)



torch.save(
    model.state_dict(),
    "models/model_full_dataset.pth"
)


print("Model saved successfully")


plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    loss_history,
    marker='o'
)

plt.title("Epoch vs Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.savefig("outputs/loss_graph.png")


print("Loss graph saved successfully")