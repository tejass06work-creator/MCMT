import os
import torch
import torch.nn as nn
import torchreid
from ultralytics import YOLO


class OSNet256ExportWrapper(nn.Module):
    """
    Wraps OSNet + deterministic 512->256 orthogonal projection + L2 normalization
    into a single module so Abhishek's TensorRT engine outputs exact 256-D vectors.
    """
    def __init__(self, model_name: str = "osnet_x1_0"):
        super().__init__()
        self.backbone = torchreid.models.build_model(
            name=model_name,
            num_classes=1000,
            pretrained=True
        )
        torch.manual_seed(42)
        self.projector = nn.Linear(512, 256, bias=False)
        nn.init.orthogonal_(self.projector.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_512 = self.backbone(x)
        feat_256 = self.projector(feat_512)
        norm_256 = torch.nn.functional.normalize(feat_256, p=2, dim=1)
        return norm_256


def export_yolo(weights_path: str = "yolov8n.pt", output_dir: str = "weights"):
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Exporting YOLOv8 ({weights_path}) to ONNX...")

    model = YOLO(weights_path)
    # Exports to ONNX with opset 17 and dynamic batch size for TensorRT compatibility
    exported_path = model.export(
        format="onnx",
        imgsz=640,
        dynamic=True,
        simplify=True,
        opset=17
    )

    # Move/verify location inside weights/
    target_path = os.path.join(output_dir, os.path.basename(exported_path))
    if os.path.abspath(exported_path) != os.path.abspath(target_path):
        os.replace(exported_path, target_path)

    print(f"[SUCCESS] YOLOv8 ONNX saved to: {target_path}")


def export_osnet(model_name: str = "osnet_x1_0", output_dir: str = "weights"):
    os.makedirs(output_dir, exist_ok=True)
    target_path = os.path.join(output_dir, f"{model_name}_256d.onnx")
    print(f"[*] Exporting OSNet 256-D ({model_name}) to ONNX...")

    wrapper = OSNet256ExportWrapper(model_name=model_name)
    wrapper.eval()

    # Standard Re-ID input shape: (Batch, Channels, Height=256, Width=128)
    dummy_input = (torch.randn(1, 3, 256, 128),)

    torch.onnx.export(
        wrapper,
        dummy_input,
        target_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["crop_image"],
        output_names=["appearance_vector_256d"],
        dynamic_axes={
            "crop_image": {0: "batch_size"},
            "appearance_vector_256d": {0: "batch_size"}
        },
        dynamo=False
    )

    print(f"[SUCCESS] OSNet 256-D ONNX saved to: {target_path}")


if __name__ == "__main__":
    export_yolo(weights_path="yolov8n.pt", output_dir="weights")
    export_osnet(model_name="osnet_x1_0", output_dir="weights")
    print("\n[*] Both ONNX artifacts are ready in vision_pipeline/weights/ for Abhishek!")