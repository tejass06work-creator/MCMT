from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchreid
from torchvision import transforms

VISION_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJ_WEIGHTS_PATH = VISION_ROOT / "weights" / "osnet_proj_512_256.pt"


class OSNetExtractor:
    def __init__(
        self,
        model_name: str = "osnet_x1_0",
        device: Optional[str] = None,
        proj_weights_path: Optional[str | Path] = None,
        use_fp16: Optional[bool] = None,
    ):
        """
        Extracts 256-dimensional L2-normalized appearance embeddings matching TrackletPayload.
        Persists a deterministic 512->256 orthogonal projection matrix across processes.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.use_fp16 = (
            self.device.startswith("cuda") and torch.cuda.is_available()
            if use_fp16 is None
            else (bool(use_fp16) and self.device.startswith("cuda") and torch.cuda.is_available())
        )

        # Build standard OSNet model (512-D feature output)
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1000,
            pretrained=True,
        )
        self.model.eval()
        self.model.to(self.device)

        # Deterministic 512-D -> 256-D orthogonal projector persisted on disk
        self.proj_weights_path = (
            Path(proj_weights_path) if proj_weights_path else DEFAULT_PROJ_WEIGHTS_PATH
        )
        self.projector = self._load_or_create_projector(self.proj_weights_path)
        self.projector.eval()
        self.projector.to(self.device)

        if self.use_fp16:
            self.model.half()
        # Keep 512->256 orthogonal projector in float32 for cosine precision

        # Standard Re-ID normalization
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    @staticmethod
    def _load_or_create_projector(weights_path: Path) -> nn.Linear:
        projector = nn.Linear(512, 256, bias=False)
        if weights_path.is_file():
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            projector.load_state_dict(state)
        else:
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            rng_state = torch.get_rng_state()
            try:
                torch.manual_seed(42)
                nn.init.orthogonal_(projector.weight)
            finally:
                torch.set_rng_state(rng_state)
            torch.save(projector.state_dict(), weights_path)
        return projector

    def extract(self, frame: np.ndarray, bbox: List[int]) -> Optional[List[float]]:
        """
        Crops person, extracts features, and returns a 256-D L2-normalized embedding.
        """
        x1, y1, x2, y2 = bbox
        h, w, _ = frame.shape

        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(0, min(int(x2), w))
        y2 = max(0, min(int(y2), h))

        if x2 - x1 < 10 or y2 - y1 < 10:
            return None

        crop = frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(crop_rgb).unsqueeze(0).to(self.device)
        if self.use_fp16:
            tensor = tensor.half()

        with torch.inference_mode():
            features_512 = self.model(tensor)
            # Cast backbone features to float32 before 512->256 projection and L2 norm
            features_256 = self.projector(features_512.float())
            normalized_features = torch.nn.functional.normalize(
                features_256, p=2, dim=1
            )

        arr = normalized_features.squeeze(0).cpu().numpy()
        if arr.shape != (256,) or not np.isfinite(arr).all():
            return None

        return [float(x) for x in arr.tolist()]
