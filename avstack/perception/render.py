"""Synthetic surround cameras for the toy world, plus BEV ground-truth labels.

Stands in for CARLA's RGB cameras until a GPU machine runs the real simulator, so the
camera-to-BEV model, its training loop and the closed-loop wiring can all be built and
tested now. The road is ray-cast pixel by pixel against a flat ground plane (sampling a
map raster), and other road users are drawn as shaded 3D boxes, far to near.

Frames: ego frame is x forward, y left, z up. Camera frame is x right, y down, z forward.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from avstack.geometry import Polyline


# ---------------------------------------------------------------------------------------
# Camera rig
# ---------------------------------------------------------------------------------------
@dataclass
class Camera:
    yaw: float  # mounting yaw in the ego frame, radians (0 = forward, +pi/2 = left)
    width: int = 128
    height: int = 64
    hfov: float = np.radians(90.0)
    x: float = 0.0  # mount position in the ego frame
    y: float = 0.0
    z: float = 1.6
    pitch: float = np.radians(4.0)  # tilted slightly down

    @property
    def K(self) -> np.ndarray:
        f = (self.width / 2) / np.tan(self.hfov / 2)
        return np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1.0]])

    @property
    def R_cam_from_ego(self) -> np.ndarray:
        """Rotation taking ego-frame vectors into the camera frame."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        fwd = np.array([c, s, 0.0])
        right = np.array([s, -c, 0.0])
        down = np.array([0.0, 0.0, -1.0])
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        fwd_p = cp * fwd + sp * down  # pitch the optical axis toward the ground
        down_p = -sp * fwd + cp * down
        return np.stack([right, down_p, fwd_p])  # rows: camera x, y, z axes in ego coords

    @property
    def t_ego(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])


def default_rig() -> List[Camera]:
    return [Camera(yaw=np.radians(a)) for a in (0, 90, 180, 270)]


# ---------------------------------------------------------------------------------------
# Map raster (road, lane markings) for ground ray casting
# ---------------------------------------------------------------------------------------
ASPHALT = np.array([72, 72, 78], dtype=np.float32)
GRASS = np.array([70, 110, 55], dtype=np.float32)
PAINT = np.array([225, 225, 220], dtype=np.float32)
STOP = np.array([235, 235, 235], dtype=np.float32)
SKY = (150, 180, 215)


class MapRaster:
    """Top-down colour raster of the road around a route, sampled when ray casting."""

    def __init__(self, route: Polyline, road_left: float, road_right: float, lanes: Sequence[float],
                 stop_lines: Sequence[float] = (), res: float = 0.25, margin: float = 40.0,
                 extra_roads: Sequence[tuple] = ()):
        """``extra_roads``: (Polyline, left, right) for crossing roads, drawn without markings."""
        self.res = res
        allxy = np.vstack([route.xy] + [r[0].xy for r in extra_roads])
        lo = allxy.min(axis=0) - margin
        hi = allxy.max(axis=0) + margin
        self.origin = lo
        nx, ny = (np.ceil((hi - lo) / res)).astype(int)
        gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * res, lo[1] + (np.arange(ny) + 0.5) * res, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        tree = cKDTree(route.xy)
        _, idx = tree.query(pts)
        dx = pts[:, 0] - route.xy[idx, 0]
        dy = pts[:, 1] - route.xy[idx, 1]
        yaw = route.yaw[idx]
        d = -dx * np.sin(yaw) + dy * np.cos(yaw)  # lateral offset, + left
        along = dx * np.cos(yaw) + dy * np.sin(yaw)
        s = route.s[idx] + along
        road = (d <= road_left) & (d >= -road_right) & (s >= -5) & (s <= route.length + 30)
        img = np.where(road[:, None], ASPHALT, GRASS)
        edge = road & ((np.abs(d - road_left + 0.15) < 0.1) | (np.abs(d + road_right - 0.15) < 0.1))
        lanes = sorted(lanes)
        dash = (np.mod(s, 6.0) < 3.0)
        for a, b in zip(lanes[:-1], lanes[1:]):
            edge |= road & dash & (np.abs(d - 0.5 * (a + b)) < 0.08)
        img[edge] = PAINT
        for sl in stop_lines:
            img[road & (np.abs(s - sl) < 0.25) & (d < 1.75) & (d > -road_right)] = STOP
        for xr, left, right in extra_roads:
            _, idx2 = cKDTree(xr.xy).query(pts)
            dx2, dy2, yaw2 = pts[:, 0] - xr.xy[idx2, 0], pts[:, 1] - xr.xy[idx2, 1], xr.yaw[idx2]
            d2 = -dx2 * np.sin(yaw2) + dy2 * np.cos(yaw2)
            s2 = xr.s[idx2] + dx2 * np.cos(yaw2) + dy2 * np.sin(yaw2)
            on = (d2 <= left) & (d2 >= -right) & (s2 >= 0) & (s2 <= xr.length)
            img[on & ~road] = ASPHALT
            road = road | on
        self.road = road.reshape(nx, ny)
        self.img = img.reshape(nx, ny, 3)

    def sample(self, xy: np.ndarray) -> np.ndarray:
        ij = np.floor((xy - self.origin) / self.res).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.img.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.img.shape[1])
        out = np.tile(GRASS, (len(xy), 1))
        out[ok] = self.img[ij[ok, 0], ij[ok, 1]]
        return out

    def sample_road(self, xy: np.ndarray) -> np.ndarray:
        ij = np.floor((xy - self.origin) / self.res).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.road.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.road.shape[1])
        out = np.zeros(len(xy), dtype=bool)
        out[ok] = self.road[ij[ok, 0], ij[ok, 1]]
        return out


# ---------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------
def _ground_rays(cam: Camera) -> Tuple[np.ndarray, np.ndarray]:
    """Ego-frame ground-plane hit point (x, y) for each pixel, and a mask of pixels that hit."""
    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    rays_cam = np.linalg.inv(cam.K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    rays_ego = cam.R_cam_from_ego.T @ rays_cam  # (3, N)
    t = -cam.z / np.minimum(rays_ego[2], -1e-6)
    hit = (rays_ego[2] < -1e-3) & (t < 200.0)
    pts = cam.t_ego[:, None] + rays_ego * t
    return pts[:2].T, hit


def _box_vertices(x, y, yaw, length, width, height) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = length / 2, width / 2
    base = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    rot = np.array([[c, -s], [s, c]])
    b = base @ rot.T + [x, y]
    return np.vstack([np.c_[b, np.zeros(4)], np.c_[b, np.full(4, height)]])


FACES = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]  # front, right, back, left, top


def _clip_near(poly: np.ndarray, near: float = 0.3) -> np.ndarray:
    """Sutherland-Hodgman clip of a camera-frame polygon against z = near."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[2] >= near, b[2] >= near
        if ina:
            out.append(a)
        if ina != inb:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


CLOTHES = np.array([[200, 60, 60], [40, 60, 150], [30, 30, 30], [220, 220, 210], [90, 140, 60], [230, 170, 40],
                    [120, 80, 50], [150, 60, 160], [180, 30, 30], [70, 70, 80]])


def agent_color(kind: str, agent_id: int) -> np.ndarray:
    if kind == "pedestrian":  # varied clothing, so colour alone can't tell people from cars
        return CLOTHES[np.random.default_rng(agent_id * 104729 + 11).integers(len(CLOTHES))].astype(np.float32)
    if kind == "static":
        return np.array([230, 140, 40], dtype=np.float32)
    rng = np.random.default_rng(agent_id * 7919 + 3)
    palette = np.array([[30, 60, 160], [180, 30, 30], [220, 220, 220], [30, 30, 30], [40, 120, 60], [200, 180, 40]])
    return palette[rng.integers(len(palette))].astype(np.float32)


HEIGHT = {"vehicle": 1.5, "pedestrian": 1.75, "static": 0.9}


class SurroundRenderer:
    def __init__(self, raster: MapRaster, cams: List[Camera] = None):
        self.raster = raster
        self.cams = cams or default_rig()
        self._rays = [_ground_rays(c) for c in self.cams]

    def render(self, ego_x: float, ego_y: float, ego_yaw: float, agents, rng: np.random.Generator = None,
               props: Sequence["Prop"] = ()) -> np.ndarray:
        """Return (n_cams, H, W, 3) uint8 images. ``props`` are extra solid boxes (traffic lights)."""
        c, s = np.cos(ego_yaw), np.sin(ego_yaw)
        R_we = np.array([[c, -s], [s, c]])  # ego -> world (2D)
        imgs = []
        for cam, (gxy, hit) in zip(self.cams, self._rays):
            H, W = cam.height, cam.width
            canvas = np.empty((H * W, 3), dtype=np.float32)
            canvas[:] = SKY
            world = gxy[hit] @ R_we.T + [ego_x, ego_y]
            col = self.raster.sample(world)
            dist = np.linalg.norm(gxy[hit], axis=1)
            fog = np.clip(dist / 120.0, 0, 0.6)[:, None]
            canvas[hit] = col * (1 - fog) + np.array(SKY) * fog
            img = Image.fromarray(canvas.reshape(H, W, 3).astype(np.uint8))
            draw = ImageDraw.Draw(img)
            # boxes, far to near
            polys = []
            solids = []
            for a in agents:
                if a.kind == "pedestrian":  # dark legs and a coloured torso
                    solids.append((a.x, a.y, a.yaw, 0.35, 0.45, 0.85, 0.0, np.array([45, 45, 55], np.float32)))
                    solids.append((a.x, a.y, a.yaw, a.length * 0.7, a.width, 0.75, 0.85, agent_color(a.kind, a.id)))
                    solids.append((a.x, a.y, a.yaw, 0.25, 0.25, 0.25, 1.6, np.array([200, 160, 130], np.float32)))
                else:
                    solids.append((a.x, a.y, a.yaw, a.length, a.width, HEIGHT.get(a.kind, 1.5), 0.0,
                                   agent_color(a.kind, a.id)))
            solids += [(p.x, p.y, p.yaw, p.length, p.width, p.height, p.z0, np.asarray(p.color, np.float32))
                       for p in props]
            for (ax, ay, ayaw, length, width, height, z0, base) in solids:
                ex, ey = R_we.T @ (np.array([ax, ay]) - [ego_x, ego_y])
                if ex * ex + ey * ey > 80.0 ** 2:
                    continue
                verts = _box_vertices(ex, ey, ayaw - ego_yaw, length, width, height)
                verts[:, 2] += z0
                vc = (cam.R_cam_from_ego @ (verts - cam.t_ego).T).T
                for fi, face in enumerate(FACES):
                    p = _clip_near(vc[list(face)])
                    if len(p) < 3:
                        continue
                    shade = (1.0, 0.75, 0.6, 0.8, 1.15)[fi]
                    uv = (cam.K @ p.T).T
                    uv = uv[:, :2] / uv[:, 2:3]
                    polys.append((float(np.mean(p[:, 2])), uv, np.clip(base * shade, 0, 255)))
            for _, uv, colr in sorted(polys, key=lambda t: -t[0]):
                draw.polygon([tuple(q) for q in uv], fill=tuple(int(v) for v in colr))
            arr = np.asarray(img, dtype=np.float32)
            if rng is not None:  # lighting and sensor noise
                arr = arr * rng.uniform(0.8, 1.2) + rng.normal(0, 4.0, arr.shape)
            imgs.append(np.clip(arr, 0, 255).astype(np.uint8))
        return np.stack(imgs)


# ---------------------------------------------------------------------------------------
# Traffic lights
# ---------------------------------------------------------------------------------------
@dataclass
class Prop:
    x: float
    y: float
    yaw: float
    length: float
    width: float
    height: float
    z0: float
    color: tuple


LAMP = {"red": (255, 40, 30), "yellow": (255, 200, 20), "green": (40, 255, 90)}
LAMP_Z = {"red": 0.85, "yellow": 0.47, "green": 0.09}  # above the bottom of the head


def light_props(route: Polyline, stop_s: float, state: str, road_right: float) -> List[Prop]:
    """A far-side signal: pole and head on the right, 12 m past the stop line, facing the ego."""
    x, y, yaw = route.point_at(stop_s + 12.0)
    d = -(road_right + 1.0)
    px, py = x - d * np.sin(yaw), y + d * np.cos(yaw)
    back = yaw + np.pi  # the lamp face points back down the road
    out = [Prop(px, py, yaw, 0.2, 0.2, 2.8, 0.0, (60, 60, 60)),  # pole
           Prop(px, py, yaw, 0.35, 0.5, 1.2, 2.8, (30, 30, 30))]  # head
    if state in LAMP:
        fx, fy = px + 0.2 * np.cos(back), py + 0.2 * np.sin(back)
        out.append(Prop(fx, fy, yaw, 0.06, 0.34, 0.3, 2.8 + LAMP_Z[state], LAMP[state]))
    return out


def tele_camera() -> Camera:
    """Narrow forward camera for traffic lights, tilted slightly up."""
    return Camera(yaw=0.0, width=192, height=96, hfov=np.radians(30.0), pitch=np.radians(-3.0))


# ---------------------------------------------------------------------------------------
# BEV labels
# ---------------------------------------------------------------------------------------
@dataclass
class BEVGrid:
    x_min: float = -19.2
    x_max: float = 44.8
    y_min: float = -25.6
    y_max: float = 25.6
    res: float = 0.8

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(round((self.x_max - self.x_min) / self.res)), int(round((self.y_max - self.y_min) / self.res)))

    def cell_centers(self) -> np.ndarray:
        nx, ny = self.shape
        gx, gy = np.meshgrid(self.x_min + (np.arange(nx) + 0.5) * self.res,
                             self.y_min + (np.arange(ny) + 0.5) * self.res, indexing="ij")
        return np.stack([gx, gy], axis=-1)  # (nx, ny, 2) in the ego frame

    def to_index(self, x: np.ndarray, y: np.ndarray):
        i = np.floor((x - self.x_min) / self.res).astype(int)
        j = np.floor((y - self.y_min) / self.res).astype(int)
        return i, j


CLASSES = ("vehicle", "pedestrian", "drivable")


def bev_labels(grid: BEVGrid, raster: MapRaster, ego_x, ego_y, ego_yaw, agents) -> np.ndarray:
    """(3, nx, ny) binary maps in the ego frame: vehicles (incl. static), pedestrians, drivable."""
    nx, ny = grid.shape
    centers = grid.cell_centers().reshape(-1, 2)
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    world = centers @ np.array([[c, s], [-s, c]]) + [ego_x, ego_y]
    out = np.zeros((3, nx * ny), dtype=np.uint8)
    out[2] = raster.sample_road(world)
    for a in agents:
        rel = world - [a.x, a.y]
        ca, sa = np.cos(a.yaw), np.sin(a.yaw)
        lon = rel[:, 0] * ca + rel[:, 1] * sa
        lat = -rel[:, 0] * sa + rel[:, 1] * ca
        hl = max(a.length / 2, grid.res / 2)
        hw = max(a.width / 2, grid.res / 2)
        inside = (np.abs(lon) <= hl) & (np.abs(lat) <= hw)
        out[1 if a.kind == "pedestrian" else 0, inside] = 1
    return out.reshape(3, nx, ny)
