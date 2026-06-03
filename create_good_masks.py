import os
import cv2
import numpy as np


good_image_folder = "bottle/train/good"

good_mask_folder = "bottle/train/good_masks"


image_files = os.listdir(good_image_folder)


for file in image_files:

    image_path = os.path.join(
        good_image_folder,
        file
    )

    image = cv2.imread(image_path)

    height, width, _ = image.shape


    black_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )


    mask_name = file.replace(
        ".png",
        "_mask.png"
    )


    mask_path = os.path.join(
        good_mask_folder,
        mask_name
    )


    cv2.imwrite(
        mask_path,
        black_mask
    )


print("Good masks created successfully")