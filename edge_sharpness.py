#!/usr/bin/env python
"""Interactive myocardium -> blood edge sharpness on short-axis NIfTI images.

For every short-axis slice the user clicks pairs of points:
    1st click = myocardium, 2nd click = blood, 3rd = myocardium, 4th = blood, ...
Each pair defines a segment. The signal is sampled along every segment, checked
for a (roughly) monotonic increase from myocardium to blood, fitted with a
sigmoid, and the 20 %-80 % rise distance (mm) of the fit is reported.

Keys in the viewer
    left click        add point (alternates myocardium / blood)
    right click       remove the last point (same as backspace)
    backspace / del   remove the last point (press twice = remove a whole segment)
    enter / right     validate the slice and go to the next one
    left arrow        go back to the previous slice (points are kept)
    escape            stop annotating this image (remaining slices = no points)
    o / p             matplotlib zoom / pan (clicks are ignored while active)

Reference mode (--ref REF.nii.gz): draw only on REF. Per slice, click points along the
middle of the myocardium (an arc, part of the ring), then the blood-pool center
(shift+click, or c then click). One segment is built every --angle-step degrees around
the center: it starts on the arc and runs perpendicular to the arc tangent toward the
center, for --length-frac * r (r = arc point to center). The same segments are then
measured on REF and on every other input volume (mapped through the affines if the
grids differ).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

# Free the keys we use from matplotlib's default shortcuts (must happen before
# any figure is created).
for _k in ("keymap.back", "keymap.forward", "keymap.quit", "keymap.quit_all"):
    if _k in matplotlib.rcParams:
        matplotlib.rcParams[_k] = []

import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.special import expit  # noqa: E402

LN4 = math.log(4.0)  # sigmoid 20%->80% distance = 2*w*ln(4)

# Display only: 180 deg rotation followed by a left-right flip, i.e. only the
# vertical axis is reversed. Coordinates saved in points.json / segments.csv stay
# voxel indices, whatever the display.
FLIP_X = False
FLIP_Y = True


def _set_view(ax, xlim, ylim):
    """Set axis limits given in increasing order, applying the display orientation."""
    if FLIP_X:
        xlim = xlim[::-1]
    if FLIP_Y:
        ylim = ylim[::-1]
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


# --------------------------------------------------------------------------- #
# Image loading
# --------------------------------------------------------------------------- #
@dataclass
class Volume:
    path: Path
    data: np.ndarray  # (n_slices, ni, nj) - slice axis moved first
    spacing: tuple[float, float]  # in-plane spacing (mm) along (i, j)
    slice_axis: int
    frame: int | None
    affine: np.ndarray = field(default_factory=lambda: np.eye(4))  # voxel (original order) -> world

    @property
    def inplane_axes(self) -> list[int]:
        return [a for a in range(3) if a != self.slice_axis]

    def to_world(self, z: float, i: float, j: float) -> np.ndarray:
        """(slice, i, j) in this volume's slice-first indexing -> world coordinates (mm)."""
        idx = np.zeros(3)
        idx[self.slice_axis] = z
        idx[self.inplane_axes[0]], idx[self.inplane_axes[1]] = i, j
        return (self.affine @ np.append(idx, 1.0))[:3]

    def from_world(self, xyz) -> tuple[float, float, float]:
        """World coordinates (mm) -> (slice, i, j) in this volume's slice-first indexing."""
        idx = (np.linalg.inv(self.affine) @ np.append(np.asarray(xyz, float), 1.0))[:3]
        a0, a1 = self.inplane_axes
        return float(idx[self.slice_axis]), float(idx[a0]), float(idx[a1])

    def same_grid(self, other: "Volume") -> bool:
        return (self.data.shape == other.data.shape and self.slice_axis == other.slice_axis
                and np.allclose(self.affine, other.affine, atol=1e-3))

    @property
    def stem(self) -> str:
        name = self.path.name
        for ext in (".nii.gz", ".nii"):
            if name.endswith(ext):
                return name[: -len(ext)]
        return self.path.stem


def load_volume(path: Path, slice_axis: int | None, frame: int | None) -> Volume:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj).astype(np.float64)
    zooms = [float(z) for z in img.header.get_zooms()]
    data = np.squeeze(data) if data.ndim > 3 and 1 in data.shape[3:] else data
    used_frame = None
    if data.ndim == 4:
        used_frame = 0 if frame is None else frame
        data = data[..., used_frame]
    elif data.ndim == 2:
        data = data[..., None]
    if data.ndim != 3:
        raise ValueError(f"{path.name}: unsupported shape {data.shape}")
    zooms = (zooms + [1.0, 1.0, 1.0])[:3]

    if slice_axis is None:
        # Axis with the fewest voxels (stack of short-axis slices); ties -> thickest.
        slice_axis = min(range(3), key=lambda a: (data.shape[a], -round(zooms[a], 3)))
    inplane = [a for a in range(3) if a != slice_axis]
    data = np.nan_to_num(np.moveaxis(data, slice_axis, 0))
    return Volume(
        path=path,
        data=data,
        spacing=(zooms[inplane[0]], zooms[inplane[1]]),
        slice_axis=slice_axis,
        frame=used_frame,
        affine=np.asarray(img.affine, float),
    )


# --------------------------------------------------------------------------- #
# Annotation (points stored as [myo_i, myo_j, blood_i, blood_j] in voxel units)
# --------------------------------------------------------------------------- #
def points_file(outdir: Path) -> Path:
    return outdir / "points.json"


def save_points(outdir: Path, vol: Volume, slices: dict, visited: set, complete: bool,
                reference: str | None = None):
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {"reference": reference} if reference else {}
    payload |= {
        "image": str(vol.path),
        "slice_axis": vol.slice_axis,
        "frame": vol.frame,
        "shape": list(vol.data.shape),
        "spacing_mm": list(vol.spacing),
        "complete": complete,
        "visited": sorted(int(s) for s in visited),
        "segments": {str(k): v for k, v in sorted(slices.items()) if v},
    }
    points_file(outdir).write_text(json.dumps(payload, indent=1))


def load_points(outdir: Path):
    f = points_file(outdir)
    if not f.exists():
        return None
    payload = json.loads(f.read_text())
    slices = {int(k): [list(map(float, s)) for s in v] for k, v in payload["segments"].items()}
    return slices, set(payload.get("visited", [])), bool(payload.get("complete", False))


class Annotator:
    MYO_COLOR = "#ff3b3b"
    BLOOD_COLOR = "#22d3ee"

    def __init__(self, vol: Volume, outdir: Path, slices=None, visited=None, start=0):
        self.vol = vol
        self.outdir = outdir
        self.n = vol.data.shape[0]
        self.slices: dict[int, list[list[float]]] = slices or {}
        self.visited: set[int] = visited or set()
        self.pending: list[float] | None = None  # myocardium point waiting for its blood point
        self.idx = start
        self.complete = False
        self.finished = False

        self.fig, self.ax = plt.subplots(figsize=(9, 9))
        self.fig.canvas.manager.set_window_title(f"Edge sharpness - {vol.path.name}")
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.im = None
        self.draw(reset_view=True)

    # -- helpers ------------------------------------------------------------
    def _segments(self) -> list[list[float]]:
        return self.slices.setdefault(self.idx, [])

    def _toolbar_busy(self) -> bool:
        tb = getattr(self.fig.canvas.manager, "toolbar", None)
        return tb is not None and str(getattr(tb, "mode", "")) != ""

    def draw(self, reset_view=False):
        sl = self.vol.data[self.idx]
        lo, hi = np.percentile(sl, [0.5, 99.5]) if sl.any() else (0.0, 1.0)
        si, sj = self.vol.spacing
        # Display i along x and j along y (origin lower), aspect from spacing.
        xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.clear()
        self.im = self.ax.imshow(
            sl.T, cmap="gray", origin="lower", vmin=lo, vmax=hi if hi > lo else lo + 1,
            aspect=sj / si, interpolation="nearest",
        )
        if reset_view:
            _set_view(self.ax, (-0.5, sl.shape[0] - 0.5), (-0.5, sl.shape[1] - 0.5))
        else:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        for k, (mi, mj, bi, bj) in enumerate(self._segments()):
            self.ax.plot([mi, bi], [mj, bj], "-", color="yellow", lw=1.2)
            self.ax.plot(mi, mj, "o", color=self.MYO_COLOR, ms=5)
            self.ax.plot(bi, bj, "x", color=self.BLOOD_COLOR, ms=7, mew=2)
            self.ax.annotate(str(k + 1), (bi, bj), color="yellow", fontsize=8,
                             xytext=(3, 3), textcoords="offset points")
        if self.pending is not None:
            self.ax.plot(*self.pending, "o", color=self.MYO_COLOR, ms=6, mfc="none", mew=2)
        nxt = "BLOOD" if self.pending is not None else "MYOCARDIUM"
        self.ax.set_title(
            f"{self.vol.path.name}\nslice {self.idx + 1}/{self.n}  |  segments: "
            f"{len(self._segments())}  |  next click: {nxt}\n"
            "click: add point   backspace/right-click: undo   enter: next slice   "
            "←: previous   esc: finish",
            fontsize=9,
        )
        self.ax.set_axis_off()
        self.fig.canvas.draw_idle()

    def _save(self):
        save_points(self.outdir, self.vol, self.slices, self.visited, self.complete)

    # -- actions ------------------------------------------------------------
    def add_point(self, x: float, y: float):
        if self.pending is None:
            self.pending = [x, y]
        else:
            self._segments().append([*self.pending, x, y])
            self.pending = None
        self.draw()

    def undo(self):
        if self.pending is not None:
            self.pending = None
        elif self._segments():
            mi, mj, _, _ = self._segments().pop()
            self.pending = [mi, mj]  # removing the blood point leaves the myo point
        self.draw()

    def goto(self, new_idx: int):
        if self.pending is not None:
            print(f"  slice {self.idx + 1}: unpaired myocardium point discarded")
            self.pending = None
        self.visited.add(self.idx)
        if new_idx >= self.n:
            self.complete = True
            self.finish()
            return
        self.idx = max(0, new_idx)
        self._save()
        self.draw()

    def finish(self):
        self.finished = True
        self._save()
        plt.close(self.fig)

    # -- events -------------------------------------------------------------
    def on_click(self, ev):
        if ev.inaxes is not self.ax or self._toolbar_busy() or ev.xdata is None:
            return
        if ev.button == 1:
            self.add_point(float(ev.xdata), float(ev.ydata))
        elif ev.button == 3:
            self.undo()

    def on_key(self, ev):
        key = ev.key
        if key in ("backspace", "delete"):
            self.undo()
        elif key in ("enter", "return", "right"):
            self.goto(self.idx + 1)
        elif key == "left":
            self.goto(self.idx - 1)
        elif key == "escape":
            if self.pending is not None:
                self.pending = None
            self.visited.add(self.idx)
            self.complete = True
            self.finish()

    def on_close(self, _ev):
        if not self.finished:
            self.finished = True
            self.pending = None
            self._save()
            print("  window closed: annotation saved as incomplete "
                  "(use --reuse-points to resume)")

    def run(self):
        plt.show()
        return {k: v for k, v in self.slices.items() if v}


# --------------------------------------------------------------------------- #
# Reference mode: arc through the myocardium + blood-pool center -> segments
# --------------------------------------------------------------------------- #
@dataclass
class ArcParams:
    angle_step_deg: float = 5.0  # angular spacing of the segments, seen from the blood-pool center
    length_frac: float = 0.5  # segment length as a fraction of r = |arc point - center|
    direction: str = "normal"  # "normal": perpendicular to the arc tangent; "radial": toward the center
    tangent_window_mm: float = 3.0  # half-width of the arc stretch used for the tangent


def generate_arc_segments(arc_vox, center_vox, spacing, p: ArcParams) -> list[list[float]]:
    """Segments [myo_i, myo_j, end_i, end_j] (voxels) from an arc drawn in the myocardium.

    One segment every p.angle_step_deg (angle around the blood-pool center), starting where
    the ray from the center crosses the arc and going inward along the arc normal (or toward
    the center) for p.length_frac * r, r being the arc-point-to-center distance.
    """
    if center_vox is None or len(arc_vox) < 2:
        return []
    s = np.asarray(spacing, float)
    P = np.asarray(arc_vox, float) * s  # work in mm
    C = np.asarray(center_vox, float) * s
    seg_len = np.hypot(*np.diff(P, axis=0).T)
    keep = np.r_[True, seg_len > 1e-9]  # drop repeated points
    P = P[keep]
    if len(P) < 2:
        return []
    d = np.diff(P, axis=0)
    seg_len = np.hypot(d[:, 0], d[:, 1])
    cum = np.r_[0.0, np.cumsum(seg_len)]

    def point_at(sv):
        sv = min(max(sv, 0.0), cum[-1])
        return np.array([np.interp(sv, cum, P[:, 0]), np.interp(sv, cum, P[:, 1])])

    ang = np.unwrap(np.arctan2(P[:, 1] - C[1], P[:, 0] - C[0]))
    a_lo, a_hi = float(ang.min()), float(min(ang.max(), ang.min() + 2 * np.pi - 1e-9))
    step = math.radians(p.angle_step_deg)
    n = int(math.floor((a_hi - a_lo) / step + 1e-9))
    thetas = a_lo + (a_hi - a_lo - n * step) / 2 + step * np.arange(n + 1)  # centred on the arc

    out = []
    for th in thetas:
        ray = np.array([math.cos(th), math.sin(th)])
        best = None
        for k in range(len(d)):
            # C + t*ray = P[k] + u*d[k]
            m = np.array([[ray[0], -d[k, 0]], [ray[1], -d[k, 1]]])
            det = np.linalg.det(m)
            if abs(det) < 1e-12:
                continue
            t, u = np.linalg.solve(m, P[k] - C)
            if t > 0 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best[0]):
                best = (t, k, u)
        if best is None:
            continue
        t, k, u = best
        q = C + t * ray
        r = float(t)
        if p.direction == "radial":
            nrm = (C - q) / r
        else:
            sq = cum[k] + u * seg_len[k]
            tan = point_at(sq + p.tangent_window_mm) - point_at(sq - p.tangent_window_mm)
            if np.hypot(*tan) < 1e-9:
                continue
            nrm = np.array([-tan[1], tan[0]]) / np.hypot(*tan)
            if np.dot(nrm, C - q) < 0:
                nrm = -nrm
        e = q + nrm * p.length_frac * r
        out.append([float(q[0] / s[0]), float(q[1] / s[1]), float(e[0] / s[0]), float(e[1] / s[1])])
    return out


def arcs_file(outdir: Path) -> Path:
    return outdir / "arcs.json"


def save_arcs(outdir: Path, vol: Volume, arcs: dict, visited: set, complete: bool, p: ArcParams):
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "image": str(vol.path),
        "slice_axis": vol.slice_axis,
        "shape": list(vol.data.shape),
        "spacing_mm": list(vol.spacing),
        "complete": complete,
        "visited": sorted(int(s) for s in visited),
        "params": p.__dict__,
        "arcs": {str(k): v for k, v in sorted(arcs.items()) if v["arc"] or v["center"]},
    }
    arcs_file(outdir).write_text(json.dumps(payload, indent=1))


def load_arcs(outdir: Path):
    f = arcs_file(outdir)
    if not f.exists():
        return None
    payload = json.loads(f.read_text())
    arcs = {int(k): {"arc": [list(map(float, q)) for q in v.get("arc", [])],
                     "center": list(map(float, v["center"])) if v.get("center") else None}
            for k, v in payload["arcs"].items()}
    return arcs, set(payload.get("visited", [])), bool(payload.get("complete", False))


class ArcAnnotator:
    """Per slice: click points along the myocardium (an arc, part of the ring), then the
    blood-pool center (shift+click, or press c then click). Segments are previewed live."""

    ARC_COLOR = "#ff3b3b"
    CENTER_COLOR = "#22d3ee"

    def __init__(self, vol: Volume, outdir: Path, params: ArcParams, arcs=None, visited=None,
                 start=0):
        self.vol, self.outdir, self.p = vol, outdir, params
        self.n = vol.data.shape[0]
        self.arcs: dict[int, dict] = arcs or {}
        self.visited: set[int] = visited or set()
        self.history: dict[int, list[str]] = {
            z: ["arc"] * len(a["arc"]) + (["center"] if a["center"] else [])
            for z, a in self.arcs.items()}
        self.center_mode = False
        self.warning = ""
        self.idx = start
        self.complete = False
        self.finished = False
        self.fig, self.ax = plt.subplots(figsize=(9, 9))
        self.fig.canvas.manager.set_window_title(f"Edge sharpness (reference) - {vol.path.name}")
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.draw(reset_view=True)

    def _cur(self) -> dict:
        return self.arcs.setdefault(self.idx, {"arc": [], "center": None})

    def _toolbar_busy(self) -> bool:
        tb = getattr(self.fig.canvas.manager, "toolbar", None)
        return tb is not None and str(getattr(tb, "mode", "")) != ""

    def draw(self, reset_view=False):
        sl = self.vol.data[self.idx]
        lo, hi = np.percentile(sl, [0.5, 99.5]) if sl.any() else (0.0, 1.0)
        si, sj = self.vol.spacing
        xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.clear()
        self.ax.imshow(sl.T, cmap="gray", origin="lower", vmin=lo, vmax=hi if hi > lo else lo + 1,
                       aspect=sj / si, interpolation="nearest")
        if reset_view:
            _set_view(self.ax, (-0.5, sl.shape[0] - 0.5), (-0.5, sl.shape[1] - 0.5))
        else:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        cur = self._cur()
        segs = generate_arc_segments(cur["arc"], cur["center"], self.vol.spacing, self.p)
        for mi, mj, bi, bj in segs:
            self.ax.plot([mi, bi], [mj, bj], "-", color="yellow", lw=1.0)
        if cur["arc"]:
            a = np.asarray(cur["arc"])
            self.ax.plot(a[:, 0], a[:, 1], "-o", color=self.ARC_COLOR, ms=4, lw=1.5)
        if cur["center"]:
            self.ax.plot(*cur["center"], "x", color=self.CENTER_COLOR, ms=10, mew=2.5)
        nxt = "BLOOD-POOL CENTER" if self.center_mode else "myocardium arc point"
        self.ax.set_title(
            f"{self.vol.path.name}  (reference)\nslice {self.idx + 1}/{self.n}  |  arc points: "
            f"{len(cur['arc'])}  |  center: {'set' if cur['center'] else 'not set'}  |  segments: "
            f"{len(segs)}  |  next click: {nxt}\n"
            "click: arc point   c then click (or shift/middle click): blood-pool center   "
            "backspace/right-click: undo   enter: next   ←: previous   esc: finish"
            + (f"\n{self.warning}" if self.warning else ""),
            fontsize=9, color="red" if self.warning else "black",
        )
        self.ax.set_axis_off()
        self.fig.canvas.draw_idle()

    def _save(self):
        save_arcs(self.outdir, self.vol, self.arcs, self.visited, self.complete, self.p)

    def add(self, x: float, y: float, as_center: bool):
        cur, hist = self._cur(), self.history.setdefault(self.idx, [])
        if as_center:
            if cur["center"] is not None and "center" in hist:
                hist.remove("center")
            cur["center"] = [x, y]
            hist.append("center")
            self.center_mode = False
        else:
            cur["arc"].append([x, y])
            hist.append("arc")
        self.draw()

    def undo(self):
        cur, hist = self._cur(), self.history.setdefault(self.idx, [])
        if self.center_mode:
            self.center_mode = False
        elif hist:
            if hist.pop() == "center":
                cur["center"] = None
            else:
                cur["arc"].pop()
        self.draw()

    def _blocked(self) -> bool:
        """An arc without a center (or a center without an arc) cannot give segments: stay on
        the slice and say what is missing, instead of silently dropping it."""
        cur = self._cur()
        if not (cur["arc"] or cur["center"]):
            return False
        if cur["center"] is None:
            self.warning = ("BLOOD-POOL CENTER MISSING: press c then click the center "
                            "(or shift/middle click). Backspace to delete the arc.")
        elif len(cur["arc"]) < 2:
            self.warning = "ARC NEEDS AT LEAST 2 POINTS (or backspace to delete the center)"
        elif not generate_arc_segments(cur["arc"], cur["center"], self.vol.spacing, self.p):
            self.warning = "NO SEGMENT: the center must be inside the ring, facing the arc"
        else:
            return False
        print(f"  slice {self.idx + 1}: {self.warning}")
        self.draw()
        return True

    def goto(self, new_idx: int):
        self.center_mode = False
        if self._blocked():
            return
        self.warning = ""
        self.visited.add(self.idx)
        if new_idx >= self.n:
            self.complete = True
            self.finish()
            return
        self.idx = max(0, new_idx)
        self._save()
        self.draw()

    def finish(self):
        self.finished = True
        self._save()
        plt.close(self.fig)

    def on_click(self, ev):
        if ev.inaxes is not self.ax or self._toolbar_busy() or ev.xdata is None:
            return
        # ev.key is not always filled for mouse events (e.g. Qt under WSLg): also read the
        # modifiers of the click itself.
        shift = "shift" in (ev.key or "") or "shift" in (getattr(ev, "modifiers", None) or ())
        if ev.button == 1:
            self.add(float(ev.xdata), float(ev.ydata), self.center_mode or shift)
        elif ev.button == 2:  # middle click = blood-pool center
            self.add(float(ev.xdata), float(ev.ydata), True)
        elif ev.button == 3:
            self.undo()

    def on_key(self, ev):
        key = ev.key
        if key in ("backspace", "delete"):
            self.undo()
        elif key in ("c", "b"):
            self.center_mode = not self.center_mode
            self.warning = ""
            self.draw()
        elif key in ("enter", "return", "right"):
            self.goto(self.idx + 1)
        elif key == "left":
            self.goto(self.idx - 1)
        elif key == "escape":
            if self._blocked():
                return
            self.visited.add(self.idx)
            self.complete = True
            self.finish()

    def on_close(self, _ev):
        if not self.finished:
            self.finished = True
            self._save()
            print("  window closed: arcs saved as incomplete (use --reuse-points to resume)")

    def run(self):
        plt.show()
        return self.arcs


def map_segments(slices: dict, ref: Volume, vol: Volume) -> dict:
    """Move segments drawn on the reference volume onto another volume (via world coordinates).

    Identical grids keep the voxel coordinates. Otherwise each end point is mapped through the
    two affines; a segment is dropped if its ends do not land on the same slice of `vol`.
    """
    if ref.same_grid(vol):
        return {z: [list(c) for c in segs] for z, segs in slices.items()}
    out: dict[int, list[list[float]]] = {}
    dropped = 0
    for z, segs in slices.items():
        for mi, mj, bi, bj in segs:
            z1, i1, j1 = vol.from_world(ref.to_world(z, mi, mj))
            z2, i2, j2 = vol.from_world(ref.to_world(z, bi, bj))
            zz = round((z1 + z2) / 2)
            if (abs(z1 - zz) > 0.5 or abs(z2 - zz) > 0.5 or not 0 <= zz < vol.data.shape[0]):
                dropped += 1
                continue
            out.setdefault(zz, []).append([i1, j1, i2, j2])
    print(f"  grid differs from the reference: segments mapped through world coordinates"
          + (f", {dropped} dropped (not on one slice of this volume)" if dropped else ""))
    return out


# --------------------------------------------------------------------------- #
# Profile analysis
# --------------------------------------------------------------------------- #
def sigmoid(x, b, a, x0, w):
    return b + a * expit((x - x0) / w)


@dataclass
class SegmentResult:
    slice_idx: int
    seg_idx: int
    coords: list[float]
    x_mm: np.ndarray
    signal: np.ndarray
    valid: bool = False
    reason: str = ""
    params: tuple | None = None
    r2: float = float("nan")
    max_drop: float = float("nan")
    d2080_mm: float = float("nan")
    extra: dict = field(default_factory=dict)

    @property
    def length_mm(self) -> float:
        return float(self.x_mm[-1]) if len(self.x_mm) else 0.0


def sample_profile(sl: np.ndarray, coords, spacing, step_px: float):
    mi, mj, bi, bj = coords
    si, sj = spacing
    length_px = math.hypot(bi - mi, bj - mj)
    n = max(2, int(math.floor(length_px / step_px)) + 1)
    t = np.linspace(0.0, 1.0, n)
    ii = mi + t * (bi - mi)
    jj = mj + t * (bj - mj)
    sig = map_coordinates(sl, [ii, jj], order=1, mode="nearest")
    length_mm = math.hypot((bi - mi) * si, (bj - mj) * sj)
    return t * length_mm, sig


def analyse_segment(res: SegmentResult, mono_tol: float, min_r2: float, min_points: int,
                    keep_all: bool = False):
    """Fit the sigmoid and apply the inclusion criteria.

    keep_all: the criteria are still evaluated (and reported in `reason`), but the segment is
    kept as long as the sigmoid fit itself succeeds.
    """
    x, s = res.x_mm, res.signal
    if len(x) < min_points:
        res.reason = f"too few points ({len(x)} < {min_points})"
        return res
    rng = float(s.max() - s.min())
    if rng <= 0:
        res.reason = "flat profile"
        return res
    k = max(1, len(s) // 5)
    start, end = float(s[:k].mean()), float(s[-k:].mean())
    # Largest drop below the running maximum, relative to the dynamic range.
    res.max_drop = float(np.max(np.maximum.accumulate(s) - s) / rng)
    failed = ""
    if end - start < 0.5 * rng:
        failed = "signal does not increase from myocardium to blood"
    elif res.max_drop > mono_tol:
        failed = f"not monotonic (drop {res.max_drop:.0%} > {mono_tol:.0%})"
    if failed and not keep_all:
        res.reason = failed
        return res

    length = float(x[-1])
    half = start + 0.5 * (end - start)
    x0_guess = float(x[np.argmax(s >= half)]) if end > start else length / 2
    p0 = [start, max(end - start, 1e-6), x0_guess, max(length / 10, 1e-3)]
    lower = [s.min() - rng, 1e-9, -length, 1e-4]
    upper = [s.max() + rng, 3 * rng, 2 * length, 2 * length]
    p0 = list(np.clip(p0, np.array(lower) + 1e-12, np.array(upper) - 1e-12))
    try:
        popt, _ = curve_fit(sigmoid, x, s, p0=p0, bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError) as exc:
        res.reason = f"fit failed ({exc.__class__.__name__})"
        return res
    res.params = tuple(float(p) for p in popt)
    fit = sigmoid(x, *popt)
    ss_tot = float(np.sum((s - s.mean()) ** 2))
    res.r2 = 1.0 - float(np.sum((s - fit) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    _, _, x0, w = popt
    x20, x80 = x0 - w * LN4, x0 + w * LN4
    res.extra = {"x20_mm": float(x20), "x80_mm": float(x80)}
    res.d2080_mm = float(x80 - x20)
    if not failed and not (res.r2 >= min_r2):
        failed = f"poor fit (R2 {res.r2:.2f} < {min_r2:.2f})"
    if not failed and (x20 < x[0] or x80 > x[-1]):
        failed = "20-80% edge not fully inside the segment (draw a longer line)"
    if failed and not keep_all:
        res.reason = failed
        return res
    res.valid = True
    res.reason = f"kept (would be rejected: {failed})" if failed else "ok"
    return res


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _show_slice(ax, sl, spacing):
    lo, hi = np.percentile(sl, [0.5, 99.5]) if sl.any() else (0.0, 1.0)
    ax.imshow(sl.T, cmap="gray", origin="lower", vmin=lo, vmax=hi if hi > lo else lo + 1,
              aspect=spacing[1] / spacing[0], interpolation="nearest")
    _set_view(ax, (-0.5, sl.shape[0] - 0.5), (-0.5, sl.shape[1] - 0.5))
    ax.set_axis_off()


def plot_segment(res: SegmentResult, vol: Volume, path: Path):
    sl = vol.data[res.slice_idx]
    mi, mj, bi, bj = res.coords
    fig, (ax_im, ax_p) = plt.subplots(1, 2, figsize=(11, 4.5),
                                      gridspec_kw={"width_ratios": [1, 1.5]})
    _show_slice(ax_im, sl, vol.spacing)
    margin = max(15.0, 1.5 * math.hypot(bi - mi, bj - mj))
    ci, cj = (mi + bi) / 2, (mj + bj) / 2
    _set_view(ax_im, (ci - margin, ci + margin), (cj - margin, cj + margin))
    color = "lime" if res.valid else "red"
    ax_im.plot([mi, bi], [mj, bj], "-", color=color, lw=1.5)
    ax_im.plot(mi, mj, "o", color=Annotator.MYO_COLOR, ms=5)
    ax_im.plot(bi, bj, "x", color=Annotator.BLOOD_COLOR, ms=7, mew=2)
    ax_im.set_title("o myocardium   x blood", fontsize=9)

    ax_p.plot(res.x_mm, res.signal, "o", color="0.2", ms=4, label="pixels along the line")
    if res.params is not None:
        b, a, x0, w = res.params
        xf = np.linspace(res.x_mm[0], res.x_mm[-1], 400)
        ax_p.plot(xf, sigmoid(xf, *res.params), "-", color="tab:blue", lw=2, label="sigmoid fit")
        for frac, ls in ((0.2, "--"), (0.8, "--")):
            ax_p.axhline(b + frac * a, color="tab:orange", ls=ls, lw=0.8)
        x20, x80 = res.extra["x20_mm"], res.extra["x80_mm"]
        ax_p.axvspan(x20, x80, color="tab:orange", alpha=0.15,
                     label=f"20-80%: {res.d2080_mm:.2f} mm")
    ax_p.set_xlabel("distance from myocardium point (mm)")
    ax_p.set_ylabel("signal intensity")
    ax_p.legend(fontsize=8, loc="lower right")
    status = "VALID" if res.valid else "REJECTED"
    ax_p.set_title(
        f"slice {res.slice_idx + 1}, segment {res.seg_idx + 1}: {status}  "
        f"(R2={res.r2:.3f}, max drop={res.max_drop:.0%})\n{res.reason}",
        fontsize=9, color="black" if res.valid else "red",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_slice_overview(vol: Volume, slice_idx: int, results: list[SegmentResult], path: Path,
                        arc: dict | None = None):
    fig, ax = plt.subplots(figsize=(7, 7))
    _show_slice(ax, vol.data[slice_idx], vol.spacing)
    if arc and arc.get("arc"):
        a = np.asarray(arc["arc"])
        ax.plot(a[:, 0], a[:, 1], "-", color=ArcAnnotator.ARC_COLOR, lw=1.0, alpha=0.8)
    if arc and arc.get("center"):
        ax.plot(*arc["center"], "x", color=ArcAnnotator.CENTER_COLOR, ms=8, mew=2)
    for r in results:
        mi, mj, bi, bj = r.coords
        ax.plot([mi, bi], [mj, bj], "-", color="lime" if r.valid else "red", lw=1.5)
        if len(results) > 12:  # arc mode: too many segments to label legibly
            continue
        label = f"{r.seg_idx + 1}: {r.d2080_mm:.2f}" if r.valid else f"{r.seg_idx + 1}: x"
        ax.annotate(label, (bi, bj), color="yellow", fontsize=8,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"{vol.path.name} - slice {slice_idx + 1}  (green = valid, mm)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main per-image pipeline
# --------------------------------------------------------------------------- #
def process_image(path: Path, args) -> dict:
    vol = load_volume(path, args.slice_axis, args.frame)
    outdir = Path(args.out) / vol.stem
    print(f"\n=== {path.name}")
    print(f"  slices: {vol.data.shape[0]} (axis {vol.slice_axis}), in-plane "
          f"{vol.data.shape[1]}x{vol.data.shape[2]}, spacing {vol.spacing[0]:.3f} x "
          f"{vol.spacing[1]:.3f} mm" + (f", frame {vol.frame}" if vol.frame is not None else ""))

    previous = load_points(outdir) if args.reuse_points else None
    if previous is not None and previous[2]:
        slices = previous[0]
        print(f"  reusing {points_file(outdir)}")
    else:
        slices, visited, start = {}, set(), 0
        if previous is not None:
            slices, visited, _ = previous
            not_done = [s for s in range(vol.data.shape[0]) if s not in visited]
            start = not_done[0] if not_done else 0
            print(f"  resuming annotation at slice {start + 1}")
        slices = Annotator(vol, outdir, slices, visited, start).run()
    return analyse_image(vol, slices, outdir, args)


def analyse_image(vol: Volume, slices: dict, outdir: Path, args, arcs: dict | None = None) -> dict:
    path = vol.path
    seg_dir = outdir / "profiles"
    ov_dir = outdir / "overview"
    for d in (seg_dir, ov_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()

    results: list[SegmentResult] = []
    for z in sorted(slices):
        slice_results = []
        for k, coords in enumerate(slices[z]):
            x, s = sample_profile(vol.data[z], coords, vol.spacing, args.step)
            res = analyse_segment(SegmentResult(z, k, coords, x, s),
                                  args.mono_tol, args.min_r2, args.min_points,
                                  getattr(args, "keep_all", False))
            tag = "ok" if res.valid else "rejected"
            plot_segment(res, vol, seg_dir / f"slice{z + 1:03d}_seg{k + 1:02d}_{tag}.png")
            slice_results.append(res)
        if slice_results:
            plot_slice_overview(vol, z, slice_results, ov_dir / f"slice{z + 1:03d}.png",
                                (arcs or {}).get(z))
        results.extend(slice_results)

    with open(outdir / "segments.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["slice", "segment", "myo_i", "myo_j", "blood_i", "blood_j", "length_mm",
                     "n_points", "valid", "reason", "max_drop_frac", "fit_baseline",
                     "fit_amplitude", "fit_x0_mm", "fit_width_mm", "r2", "edge_20_80_mm"])
        for r in results:
            p = r.params or (float("nan"),) * 4
            wr.writerow([r.slice_idx + 1, r.seg_idx + 1, *[f"{c:.2f}" for c in r.coords],
                         f"{r.length_mm:.3f}", len(r.x_mm), int(r.valid), r.reason,
                         f"{r.max_drop:.4f}", *[f"{v:.6g}" for v in p], f"{r.r2:.4f}",
                         f"{r.d2080_mm:.4f}"])

    d = np.array([r.d2080_mm for r in results if r.valid])
    summary = {
        "image": path.name,
        "n_segments": len(results),
        "n_valid": int(d.size),
        "n_rejected": len(results) - int(d.size),
        "mean_mm": float(d.mean()) if d.size else float("nan"),
        "std_mm": float(d.std(ddof=1)) if d.size > 1 else float("nan"),
        "median_mm": float(np.median(d)) if d.size else float("nan"),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"  segments: {summary['n_segments']}  valid: {summary['n_valid']}  "
          f"rejected: {summary['n_rejected']}")
    if d.size:
        print(f"  edge 20-80% distance: mean {summary['mean_mm']:.3f} mm"
              + (f" +/- {summary['std_mm']:.3f}" if d.size > 1 else "")
              + f" (median {summary['median_mm']:.3f} mm)")
    print(f"  results in {outdir}")
    return summary


def process_with_reference(ref_path: Path, others: list[Path], args) -> list[dict]:
    """Draw arcs + blood-pool centers on the reference volume only, build the segments from
    them, and measure the same segments on the reference and on every other volume."""
    p = ArcParams(args.angle_step, args.length_frac, args.direction, args.tangent_window)
    ref = load_volume(ref_path, args.slice_axis, args.frame)
    ref_out = Path(args.out) / ref.stem
    print(f"\n=== reference: {ref_path.name}")
    print(f"  slices: {ref.data.shape[0]} (axis {ref.slice_axis}), in-plane "
          f"{ref.data.shape[1]}x{ref.data.shape[2]}, spacing {ref.spacing[0]:.3f} x "
          f"{ref.spacing[1]:.3f} mm")
    previous = load_arcs(ref_out) if args.reuse_points else None
    unfinished = sorted(z for z, a in (previous[0] if previous else {}).items()
                        if (a["arc"] or a["center"]) and not generate_arc_segments(
                            a["arc"], a["center"], ref.spacing, p))
    if previous is not None and previous[2] and not unfinished:
        arcs = previous[0]
        print(f"  reusing {arcs_file(ref_out)}")
    else:
        arcs, visited, start = {}, set(), 0
        if previous is not None:
            arcs, visited, _ = previous
            not_done = [s for s in range(ref.data.shape[0]) if s not in visited]
            start = unfinished[0] if unfinished else (not_done[0] if not_done else 0)
            print(f"  resuming annotation at slice {start + 1}"
                  + (f" (slices {[z + 1 for z in unfinished]} have no blood-pool center)"
                     if unfinished else ""))
        arcs = ArcAnnotator(ref, ref_out, p, arcs, visited, start).run()
    # Keep the saved params in step with the ones used for this run (e.g. after --reuse-points
    # with a different --angle-step), and remember whether the drawing is complete.
    saved = load_arcs(ref_out)
    save_arcs(ref_out, ref, arcs, saved[1] if saved else set(arcs), bool(saved and saved[2]), p)

    ref_slices = {z: s for z in sorted(arcs)
                  if (s := generate_arc_segments(arcs[z]["arc"], arcs[z]["center"], ref.spacing, p))}
    print(f"  {sum(map(len, ref_slices.values()))} segments on {len(ref_slices)} slices "
          f"(every {p.angle_step_deg:g} deg, length {p.length_frac:g} r, {p.direction})")

    summaries = []
    seen = set()
    for path in [ref_path, *others]:
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        vol = ref if key == ref_path.resolve() else load_volume(path, args.slice_axis, args.frame)
        outdir = Path(args.out) / vol.stem
        if vol is not ref:
            print(f"\n=== {path.name}")
        slices = map_segments(ref_slices, ref, vol)
        save_points(outdir, vol, slices, set(slices), True, reference=str(ref_path))
        summaries.append(analyse_image(vol, slices, outdir, args,
                                       arcs if ref.same_grid(vol) else None))
    return summaries


# --------------------------------------------------------------------------- #
# Box plot of the valid 20-80% distances, one box per image
# --------------------------------------------------------------------------- #
def _strip_nii(name: str) -> str:
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def read_valid_distances(summary_csv: Path) -> dict[str, np.ndarray]:
    """Valid 20-80% distances (mm) per image, read from <image>/segments.csv next to summary.csv."""
    out: dict[str, np.ndarray] = {}
    with open(summary_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            stem = _strip_nii(row["image"])
            seg = summary_csv.parent / stem / "segments.csv"
            vals = []
            if seg.exists():
                with open(seg, newline="") as fs:
                    vals = [float(r["edge_20_80_mm"]) for r in csv.DictReader(fs) if r["valid"] == "1"]
            out[stem] = np.array(vals)
    return out


# Colours used for the methods in the article's other figures (matplotlib tab10).
DEFAULT_METHOD_COLORS = {
    "Regular": "#1f77b4",
    "No correction": "#ff7f0e",
    "REPAIRit": "#2ca02c",
    "StabIR": "#d62728",
    "SAPPHIRE": "#9467bd",
}


def boxplot_edge_sharpness(summary_csv, out_path=None, labels=None, title=None,
                           formats=("png", "pdf"), colors=None) -> list[Path]:
    """Box plot (one box per image) of the valid 20-80% edge distances.

    labels: optional {image stem: display name}; it also sets the order and which
    images are shown. Without it, every image with valid segments is shown, labelled
    with its file name minus the leading series number.
    colors: optional {display name: colour}; defaults to DEFAULT_METHOD_COLORS, then tab10.
    """
    summary_csv = Path(summary_csv)
    data = read_valid_distances(summary_csv)
    if labels:
        missing = [k for k in labels if k not in data]
        if missing:
            raise KeyError(f"not in {summary_csv.name}: {missing}")
        items = [(labels[k], data[k]) for k in labels]
    else:
        items = [(k.split(" ", 1)[-1], v) for k, v in data.items()]
    skipped = [n for n, v in items if v.size == 0]
    items = [(n, v) for n, v in items if v.size > 0]
    if skipped:
        print(f"  boxplot: no valid segment, skipped: {skipped}")
    if not items:
        raise ValueError("no valid segment to plot")

    ink, muted = "#1f2328", "#59636e"
    # Same convention as the article's other box plots: method colour on the box
    # (light fill), whiskers and points; black median.
    colors = colors or {}
    default = [c for c in plt.get_cmap("tab10").colors]
    cols = [colors.get(n, DEFAULT_METHOD_COLORS.get(n, default[i % 10]))
            for i, (n, _) in enumerate(items)]
    fig, ax = plt.subplots(figsize=(1.4 + 1.25 * len(items), 4.2))
    pos = np.arange(1, len(items) + 1)
    bp = ax.boxplot([v for _, v in items], positions=pos, widths=0.5, showfliers=False,
                    patch_artist=True, medianprops=dict(color="black", lw=1.8))
    for k, c in enumerate(cols):
        bp["boxes"][k].set(facecolor=matplotlib.colors.to_rgba(c, 0.3), edgecolor=c, lw=1.4)
        for part in ("whiskers", "caps"):
            for line in bp[part][2 * k: 2 * k + 2]:
                line.set(color=c, lw=1.4)
    rng = np.random.default_rng(0)
    for p, (_, v), c in zip(pos, items, cols):
        ax.scatter(p + rng.uniform(-0.12, 0.12, v.size), v, s=22, color=c, alpha=0.85,
                   edgecolor="black", lw=0.5, zorder=3)
        ax.scatter(p, v.mean(), marker="D", s=34, color="white", edgecolor=ink, lw=1.3, zorder=4)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{n}\n(n={v.size})" for n, v in items], color=ink)
    ax.set_ylabel("Edge width, 20-80 % (mm)", color=ink)
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color="#e6e8eb", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=muted)
    ax.scatter([], [], marker="D", s=30, color="white", edgecolor=ink, label="mean")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    if title:
        ax.set_title(title, color=ink)
    fig.tight_layout()

    base = Path(out_path) if out_path else summary_csv.parent / "edge_sharpness_boxplot"
    base = base.with_suffix("") if base.suffix in (".png", ".pdf", ".svg") else base
    saved = []
    for fmt in formats:
        p = base.with_name(base.name + f".{fmt}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    for n, v in items:
        print(f"  {n:<20} n={v.size:>3}  mean={v.mean():.3f}  median={np.median(v):.3f} mm")
    return saved


def boxplot_main(argv=None):
    ap = argparse.ArgumentParser(
        description="Box plot of valid 20-80%% edge distances from an edge-sharpness summary.csv")
    ap.add_argument("summary_csv", help="summary.csv written by edge-sharpness")
    ap.add_argument("-o", "--out", default=None,
                    help="output path without extension (default: <summary dir>/edge_sharpness_boxplot)")
    ap.add_argument("--label", action="append", default=[], metavar="IMAGE_STEM=NAME",
                    help="display name for an image (repeat; sets order and selection)")
    ap.add_argument("--color", action="append", default=[], metavar="NAME=COLOR",
                    help="colour for a displayed name (repeat), e.g. 'StabIR=#d62728'")
    ap.add_argument("--title", default=None)
    ap.add_argument("--formats", default="png,pdf", help="comma-separated output formats")
    args = ap.parse_args(argv)
    labels = dict(item.split("=", 1) for item in args.label) or None
    colors = dict(item.split("=", 1) for item in args.color) or None
    for p in boxplot_edge_sharpness(args.summary_csv, args.out, labels, args.title,
                                    tuple(args.formats.split(",")), colors):
        print(f"  saved {p}")
    return 0


def collect_inputs(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(list(p.glob("*.nii.gz")) + list(p.glob("*.nii")))
        elif p.exists():
            files.append(p)
        else:
            print(f"warning: {p} not found", file=sys.stderr)
    return files


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Interactive myocardium/blood edge sharpness (20-80%% sigmoid rise, mm).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("inputs", nargs="*", help="NIfTI files and/or folders containing *.nii[.gz]")
    ap.add_argument("-o", "--out", default="edge_sharpness_results", help="output folder")
    ap.add_argument("--slice-axis", type=int, choices=[0, 1, 2], default=None,
                    help="short-axis slice axis (default: axis with the fewest voxels)")
    ap.add_argument("--frame", type=int, default=None, help="frame to use for 4D images (default 0)")
    ap.add_argument("--step", type=float, default=1.0,
                    help="sampling step along the line, in pixels (bilinear interpolation)")
    ap.add_argument("--mono-tol", type=float, default=0.2,
                    help="max allowed drop below the running maximum, as a fraction of max-min")
    ap.add_argument("--min-r2", type=float, default=0.9, help="minimum R2 of the sigmoid fit")
    ap.add_argument("--min-points", type=int, default=5, help="minimum samples along a line")
    ap.add_argument("--keep-all", action="store_true",
                    help="reject no segment: keep every segment whose sigmoid fit succeeds; the "
                         "criteria (--mono-tol, --min-r2, edge inside the line) are only reported")
    ap.add_argument("--raw-orientation", action="store_true",
                    help="display images without the default rotation 180 deg + left-right flip")
    ap.add_argument("--reuse-points", action="store_true",
                    help="reuse saved clicks (points.json): skip the viewer if the annotation "
                         "was complete, otherwise resume it")
    g = ap.add_argument_group(
        "reference mode",
        "with --ref, draw only on the reference volume: per slice an arc along the myocardium "
        "and the blood-pool center. Segments are built from them and the same segments are "
        "measured on the reference and on every input volume")
    g.add_argument("--ref", default=None, help="reference NIfTI volume to draw on")
    g.add_argument("--angle-step", type=float, default=5.0,
                   help="angle between segments (deg), seen from the blood-pool center")
    g.add_argument("--length-frac", type=float, default=0.5,
                   help="segment length as a fraction of the arc-point-to-center distance r")
    g.add_argument("--direction", choices=["normal", "radial"], default="normal",
                   help="normal: perpendicular to the arc tangent, toward the center side; "
                        "radial: straight toward the center")
    g.add_argument("--tangent-window", type=float, default=3.0,
                   help="half-length (mm) of the arc stretch used to estimate the tangent")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    global FLIP_Y
    FLIP_Y = not args.raw_orientation
    files = collect_inputs(args.inputs)
    if args.ref:
        ref = Path(args.ref)
        if not ref.exists():
            print(f"reference {ref} not found", file=sys.stderr)
            return 1
        summaries = process_with_reference(ref, files, args)
    elif not files:
        print("no NIfTI file found", file=sys.stderr)
        return 1
    else:
        summaries = [process_image(f, args) for f in files]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
        wr.writeheader()
        for s in summaries:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in s.items()})
    print("\n=== Summary (20-80% edge distance, mm)")
    for s in summaries:
        print(f"  {s['image']:<60} n={s['n_valid']:>3}/{s['n_segments']:<3} "
              f"mean={s['mean_mm']:.3f}  std={s['std_mm']:.3f}")
    print(f"  written to {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
