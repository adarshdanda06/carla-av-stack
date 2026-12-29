"""Camera perception for the stack: images -> BEV maps -> detections (world frame)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from avstack.perception.bev_model import LSSLite
from avstack.perception.bev_perception import Detection, detect
from avstack.perception.render import BEVGrid, default_rig


class CameraPerception:
    def __init__(self, model_path: str, threads: int = 1):
        torch.set_num_threads(threads)
        self.grid = BEVGrid()
        self.model = LSSLite(default_rig(), self.grid)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, images: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float
                 ) -> Tuple[np.ndarray, List[Detection]]:
        x = torch.from_numpy(images[None]).permute(0, 1, 4, 2, 3).float().div_(255.0)
        probs = self.model(x)[0].sigmoid().numpy()
        return probs, detect(probs, self.grid, ego_x, ego_y, ego_yaw)
