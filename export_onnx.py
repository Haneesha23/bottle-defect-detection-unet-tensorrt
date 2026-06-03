import torch

from models.unet import UNet


# ---------------- LOAD MODEL ----------------

model = UNet()

model.load_state_dict(
    torch.load(
        "models/final_unet_model.pth",
        map_location=torch.device("cpu"),
        weights_only=True
    )
)

model.eval()


# ---------------- DUMMY INPUT ----------------

dummy_input = torch.randn(
    1,
    3,
    256,
    256
)


# ---------------- EXPORT TO ONNX ----------------

torch.onnx.export(
    model,
    dummy_input,
    "models/final_unet_model.onnx",

    export_params=True,

    opset_version=11,

    do_constant_folding=True,

    input_names=["input"],

    output_names=["output"],

    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)


print("ONNX model exported successfully")