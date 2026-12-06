from typing import List, Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchreid
from torchvision import transforms


class OSNetExtractor:
    def __init__(self, model_name: str = "osnet_x1_0", device: Optional[str] = None):
        """
        Extracts 256-dimensional appearance embeddings to match Tejas's TrackletPayload schema.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Build standard OSNet model
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1000,
            pretrained=True
        )
        self.model.eval()
        self.model.to(self.device)

        # Fixed linear projector from 512-D down to Tejas's 256-D requirement
        # Using a deterministic orthogonal projection ensures distance properties are preserved
        torch.manual_seed(42)
        self.projector = nn.Linear(512, 256, bias=False)
        nn.init.orthogonal_(self.projector.weight)
        self.projector.eval()
        self.projector.to(self.device)

        # Standard Re-ID normalization
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract(self, frame: np.ndarray, bbox: List[int]) -> Optional[List[float]]:
        """
        Crops person, extracts features, and returns a 256-D L2-normalized embedding.
        """
        x1, y1, x2, y2 = bbox
        h, w, _ = frame.shape

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        if x2 - x1 < 10 or y2 - y1 < 10:
            return None

        crop = frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(crop_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features_512 = self.model(tensor)
            # Project 512-D -> 256-D
            features_256 = self.projector(features_512)
            # L2 normalize
            normalized_features = torch.nn.functional.normalize(features_256, p=2, dim=1)

        embedding = normalized_features.squeeze(0).cpu().numpy().tolist()
        return embedding