"""Traffic light state from the narrow forward camera.

The map says where stop lines are (as an HD map would); the camera says what colour the
signal for the next stop line shows. A small CNN classifies the tele image into
none / red / yellow / green, and a short vote over recent frames smooths flicker.
"""
from __future__ import annotations

from collections import deque
from typing import List

import numpy as np
import torch
import torch.nn as nn

from avstack.types import TrafficLight

STATES = ("none", "red", "yellow", "green")
MAX_RANGE = 60.0  # metres from the ego's nose to the stop line


def relevant_light(lights: List[TrafficLight], nose_s: float):
    """Index of the next stop line ahead within range, or None."""
    best, best_d = None, None
    for i, l in enumerate(lights):
        d = l.stop_s - nose_s
        if -1.0 <= d <= MAX_RANGE and (best_d is None or d < best_d):
            best, best_d = i, d
    return best


class LightNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 48), block(48, 64))
        self.head = nn.Linear(64 * 2, len(STATES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)  # (B, 64, 6, 12)
        # max-pool keeps a tiny bright lamp from being averaged away
        pooled = torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], dim=1)
        return self.head(pooled)


class LightPerception:
    def __init__(self, model_path: str, vote: int = 3):
        self.net = LightNet()
        self.net.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.net.eval()
        self.hist = deque(maxlen=vote)

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> str:
        x = torch.from_numpy(image[None]).permute(0, 3, 1, 2).float().div_(255.0)
        probs = self.net(x).softmax(-1)[0].numpy()
        self.hist.append(probs)
        return STATES[int(np.argmax(np.mean(self.hist, axis=0)))]
