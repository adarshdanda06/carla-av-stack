"""Camera-to-BEV network in the Lift-Splat-Shoot style, sized to train on a CPU.

1. Lift: a shared CNN turns every camera image into a feature map. For each feature cell
   it predicts a distribution over depth bins and a context vector; their outer product
   places the context at every depth along that pixel's ray.
2. Splat: each (camera, depth, cell) point has a fixed position in the ego frame (the
   rig is rigid), so it is summed into its BEV cell with one index_add.
3. Shoot: a small 2D CNN on the BEV grid predicts vehicle, pedestrian and drivable maps.

Reference: Philion and Fidler, "Lift, Splat, Shoot", ECCV 2020.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from avstack.perception.render import BEVGrid, Camera


def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class LSSLite(nn.Module):
    def __init__(self, cams: List[Camera], grid: BEVGrid, img_hw=(64, 128), depth_min=2.0, depth_max=46.0,
                 n_depth=30, ctx=48, n_classes=3, z_range=(-1.0, 3.5)):
        super().__init__()
        self.grid = grid
        self.n_cams = len(cams)
        self.n_depth = n_depth
        self.ctx = ctx
        self.encoder = nn.Sequential(
            conv_bn(3, 32, 5, 2), conv_bn(32, 48, 3, 2), conv_bn(48, 64, 3, 1),
            conv_bn(64, 96, 3, 2), conv_bn(96, 96, 3, 1))
        self.lift = nn.Conv2d(96, n_depth + ctx, 1)
        H, W = img_hw
        self.fh, self.fw = H // 8, W // 8
        nx, ny = grid.shape
        self.nx, self.ny = nx, ny
        self.register_buffer("splat_idx", self._geometry(cams, depth_min, depth_max, z_range), persistent=False)
        self.bev1 = nn.Sequential(conv_bn(ctx, 64), conv_bn(64, 64))
        self.bev2 = nn.Sequential(conv_bn(64, 96, 3, 2), conv_bn(96, 96))
        self.up = nn.Sequential(conv_bn(96 + 64, 64), conv_bn(64, 64))
        self.head = nn.Conv2d(64, n_classes, 1)
        with torch.no_grad():  # start from low probabilities for the sparse classes
            self.head.bias[:] = torch.tensor([-3.0, -4.0, 0.0][:n_classes])

    def _geometry(self, cams, dmin, dmax, z_range) -> torch.Tensor:
        """Flat BEV index for every (cam, depth, row, col) frustum point, -1 if off the grid."""
        depths = np.linspace(dmin, dmax, self.n_depth)
        u = (np.arange(self.fw) + 0.5) * 8.0
        v = (np.arange(self.fh) + 0.5) * 8.0
        uu, vv = np.meshgrid(u, v)  # (fh, fw)
        idx = np.full((len(cams), self.n_depth, self.fh, self.fw), -1, dtype=np.int64)
        for ci, cam in enumerate(cams):
            rays = np.linalg.inv(cam.K) @ np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
            rays = rays / rays[2]  # unit depth along the optical axis
            for di, d in enumerate(depths):
                p_ego = cam.R_cam_from_ego.T @ (rays * d) + cam.t_ego[:, None]
                i, j = self.grid.to_index(p_ego[0], p_ego[1])
                ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny) & \
                     (p_ego[2] >= z_range[0]) & (p_ego[2] <= z_range[1])
                flat = np.where(ok, i * self.ny + j, -1)
                idx[ci, di] = flat.reshape(self.fh, self.fw)
        return torch.from_numpy(idx)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        """imgs: (B, n_cams, 3, H, W) float in [0, 1]. Returns (B, n_classes, nx, ny) logits."""
        B, N = imgs.shape[:2]
        x = self.encoder(imgs.flatten(0, 1))
        x = self.lift(x)  # (B*N, D+C, fh, fw)
        depth = x[:, : self.n_depth].softmax(dim=1)
        ctx = x[:, self.n_depth:]
        feats = depth.unsqueeze(2) * ctx.unsqueeze(1)  # (B*N, D, C, fh, fw)
        feats = feats.view(B, N, self.n_depth, self.ctx, self.fh, self.fw)
        feats = feats.permute(0, 1, 2, 4, 5, 3).reshape(B, -1, self.ctx)  # (B, N*D*fh*fw, C)
        idx = self.splat_idx.reshape(-1)
        valid = idx >= 0
        bev = feats.new_zeros(B, self.nx * self.ny, self.ctx)
        bev.index_add_(1, idx[valid], feats[:, valid])
        bev = bev.view(B, self.nx, self.ny, self.ctx).permute(0, 3, 1, 2)
        b1 = self.bev1(bev)
        b2 = self.bev2(b1)
        up = F.interpolate(b2, size=b1.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.up(torch.cat([up, b1], dim=1)))


def bev_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos_weight = torch.tensor([4.0, 10.0, 1.0][: logits.shape[1]], device=logits.device).view(1, -1, 1, 1)
    return F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=pos_weight)


def iou_per_class(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5):
    pred = logits.sigmoid() > thr
    tgt = target.bool()
    inter = (pred & tgt).sum(dim=(0, 2, 3)).float()
    union = (pred | tgt).sum(dim=(0, 2, 3)).float()
    return (inter / union.clamp(min=1)).tolist(), inter.tolist(), union.tolist()
