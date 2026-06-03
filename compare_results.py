import cv2
import matplotlib.pyplot as plt

# Original image
img = cv2.imread("bottle/test/broken_large/000.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Ground truth mask
mask = cv2.imread(
    "bottle/ground_truth/broken_large/000_mask.png",
    cv2.IMREAD_GRAYSCALE
)

# Prediction result
pred = cv2.imread(
    "prediction_result.png",
    cv2.IMREAD_GRAYSCALE
)

# Create figure
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(pred, cmap="gray")
plt.title("Predicted Mask")
plt.axis("off")

plt.tight_layout()

# Save comparison image
plt.savefig("comparison_result.png", dpi=300)
plt.show()

print("Saved as comparison_result.png")