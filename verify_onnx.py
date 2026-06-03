import cv2
import torch
import onnxruntime
import numpy as np

from models.unet import UNet


# ---------------- LOAD PYTORCH MODEL ----------------

pytorch_model = UNet()

pytorch_model.load_state_dict(
    torch.load(
        "models/final_unet_model.pth",
        map_location=torch.device("cpu"),
        weights_only=True
    )
)

pytorch_model.eval()


# ---------------- LOAD ONNX MODEL ----------------

onnx_session = onnxruntime.InferenceSession(
    "models/final_unet_model.onnx"
)


# ---------------- LOAD TEST IMAGE ----------------

image_path = "bottle/test/broken_large/019.png"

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

image = np.expand_dims(
    image,
    axis=0
)

image = image.astype(np.float32)


# ---------------- PYTORCH PREDICTION ----------------

with torch.no_grad():

    pytorch_output = pytorch_model(
        torch.tensor(image)
    )

    pytorch_output = torch.sigmoid(
        pytorch_output
    )

    pytorch_output = pytorch_output.squeeze().numpy()


# ---------------- ONNX PREDICTION ----------------

onnx_output = onnx_session.run(
    None,
    {"input": image}
)[0]

onnx_output = 1 / (
    1 + np.exp(-onnx_output)
)

onnx_output = onnx_output.squeeze()


# ---------------- DIFFERENCE CHECK ----------------

difference = np.mean(
    np.abs(
        pytorch_output - onnx_output
    )
)


print("\n===== ONNX VERIFICATION =====\n")

print(f"Mean Difference: {difference}")


# ---------------- FINAL RESULT ----------------

if difference < 1e-5:

    print(
        "\nONNX verification successful"
    )

else:

    print(
        "\nONNX verification failed"
    )