# EdgeSharpness

Interactive measurement of the **myocardium → blood edge sharpness** on
short-axis cardiac MR images (e.g. LGE) stored as NIfTI.

For every segment you draw from the myocardium to the blood pool, the script:

1. samples the signal along the line (bilinear interpolation, 1 pixel step by default),
2. checks that the signal **increases roughly monotonically** from myocardium to
   blood; segments that look wrong are rejected and left out of the average,
3. fits a sigmoid `s(x) = b + A / (1 + exp(-(x - x0) / w))`,
4. reports the **20 %–80 % rise distance** of the fit in mm
   (`d = 2 · w · ln 4`), and averages it over all valid segments.

Each segment gets a PNG check plot showing the pixels along the line and the
fitted curve, so you can review every measurement.

## Installation

In WSL (the env lives in `~/.conda/envs/edge-sharpness`):

```bash
cd "/mnt/c/Users/bouton/Desktop/2_Areas/Scripts/EdgeSharpness"
conda env create -f environment.yml      # creates "edge-sharpness" and pip-installs this folder (-e)
conda activate edge-sharpness
```

The click window opens through WSLg (Qt backend). If it does not appear, prefix the
command with `MPLBACKEND=TkAgg`.

Example for the LGE patients:

```bash
edge-sharpness "/mnt/c/Users/bouton/Desktop/2_Areas/Acquisition MRI/@@Patients_LGE/images_nii" \
    -o "/mnt/c/Users/bouton/Desktop/2_Areas/Acquisition MRI/@@Patients_LGE/edge_sharpness"
```

(A Windows env built from the same `environment.yml` also exists. On Windows, run it from an
activated env or with `conda run`: calling the env's `python.exe` directly crashes numpy
because its BLAS DLLs are not on the PATH.)

## Usage

```powershell
edge-sharpness <file.nii.gz | folder> [more files/folders] -o <output folder>
```

A folder input processes every `*.nii` / `*.nii.gz` inside it, one after another.

### In the viewer

Each short-axis slice is shown in turn. Clicks alternate between the two ends of a segment:

| Action | Effect |
|---|---|
| left click | add a point: 1st = **myocardium** (red ●), 2nd = **blood** (cyan ✕), 3rd = myocardium, ... |
| backspace / delete / right click | remove the last point; pressing it twice removes a whole segment |
| enter (or →) | validate the slice and go to the next one; a slice can have no points |
| ← | go back to the previous slice (its points are kept) |
| escape | stop annotating this image; the remaining slices get no points |
| o / p | matplotlib zoom / pan; clicks are ignored while one is active (press it again to leave) |

The title shows the slice number, how many segments the slice has, and which point to click next.
A myocardium point with no blood point is dropped when you leave the slice.

Clicks are saved to `points.json` after every slice. If the window is closed early,
run again with `--reuse-points` to continue from the first slice you have not done yet.
When the annotation is complete, `--reuse-points` skips the viewer and only redoes the
analysis, so you can change `--step`, `--mono-tol` or `--min-r2` without clicking again.

**Tips:** draw lines roughly perpendicular to the endocardial border. Start well inside the
dark myocardium and end well inside the blood pool, because both plateaus are needed for
the fit. Avoid papillary muscles and trabeculations.

### Options

| Option | Default | Meaning |
|---|---|---|
| `-o, --out` | `edge_sharpness_results` | output folder |
| `--slice-axis {0,1,2}` | axis with the fewest voxels | short-axis slice axis |
| `--frame N` | 0 | frame used for 4D images |
| `--step` | 1.0 | sampling step along the line, in pixels (e.g. 0.5 gives more points on sharp edges) |
| `--mono-tol` | 0.2 | largest allowed drop below the running maximum, as a fraction of (max − min) |
| `--min-r2` | 0.9 | minimum R² of the sigmoid fit |
| `--min-points` | 5 | minimum number of samples along a line |
| `--raw-orientation` | off | display images without the 180° rotation + left-right flip |
| `--reuse-points` | off | reuse saved clicks (see above) |
| `--keep-all` | off | reject no segment: every segment whose sigmoid fit succeeds is kept and averaged; the rejection rules below are still checked and written in the `reason` column (`kept (would be rejected: ...)`) |

### Rejection rules

A segment is excluded from the average (but still plotted, in a file named `*_rejected.png`) when:

- it has too few samples,
- the mean of the last 20 % of the samples is not at least 50 % of the dynamic range above the mean of the first 20 % (the signal does not increase),
- the signal drops more than `--mono-tol` below its running maximum (not monotonic),
- the sigmoid fit fails or R² < `--min-r2`,
- the fitted 20 % or 80 % position falls outside the segment (the line is too short to contain the edge).

## Reference mode (draw once, measure on every volume)

With `--ref`, you draw only on a reference volume, and the same segments are measured on it
and on every other input volume:

```bash
IMG="/mnt/c/Users/bouton/Desktop/2_Areas/Acquisition MRI/@@Patients_LGE/images_nii"
edge-sharpness --ref "$IMG/124 de_fl3d_ir_bh_REPAIRit.nii.gz" \
    "$IMG/123 de_fl3d_ir_bh_StabIR.nii.gz" "$IMG/125 de_fl3d_ir_bh.nii.gz" \
    -o "/mnt/c/Users/bouton/Desktop/2_Areas/Acquisition MRI/@@Patients_LGE/edge_sharpness_ref"
```

On each slice of the reference:

| Action | Effect |
|---|---|
| left click | add a point of the **arc**: click along the middle of the myocardium, over the part of the ring you want (red line) |
| **c** then click (or shift + click, or middle click) | set the **blood-pool center** (cyan ✕); doing it again moves it. A slice with an arc but no center cannot be left: the title turns red until you add the center or delete the arc |
| backspace / delete / right click | undo the last arc point or center |
| enter (or →), ←, escape, o / p | as in the normal mode |

The segments are previewed in yellow while you draw. They are built as follows:

- one segment every `--angle-step` degrees (default 5°), measured around the blood-pool center
  over the angular span of the arc, where the ray from the center crosses the arc;
- each segment starts on the arc and runs **perpendicular to the arc tangent**, toward the
  center (`--direction radial` points straight at the center instead); the tangent is taken
  over ±`--tangent-window` mm of the arc (default 3 mm);
- its length is `--length-frac` × r (default 0.5), r being the distance from the arc point to
  the center, so it crosses the endocardium and ends inside the blood pool, not at the center.

Clicks are saved to `<out>/<reference>/arcs.json`; `--reuse-points` resumes or reuses them, so
you can change `--angle-step`, `--length-frac` or `--direction` without drawing again. Every
volume (reference included) gets the usual outputs, with the generated segments in its
`points.json` (and a `reference` key). Volumes on the same grid as the reference reuse the voxel
coordinates; otherwise the end points are mapped through the NIfTI affines, and a segment whose
ends do not fall on the same slice is dropped.

## Box plot

`edge-sharpness-boxplot` draws one box per image from a `summary.csv`, using the valid
segments listed in each image's `segments.csv`. Each box shows the individual segments as
points and the mean as a diamond, and the output is saved as PNG and PDF (300 dpi).
`--label STEM=NAME` (repeatable) renames an image and also sets the order and which images
are shown. Images with no valid segment are skipped. Boxes use the article's method colors
(No correction orange, REPAIRit green, StabIR red, Regular blue, SAPPHIRE purple; other
names get the next default matplotlib color); override with `--color "NAME=#hex"` (repeatable).

```bash
edge-sharpness-boxplot "/mnt/c/Users/bouton/Desktop/2_Areas/Acquisition MRI/@@Patients_LGE/edge_sharpness/summary.csv" \
    --label "125 de_fl3d_ir_bh=No correction" \
    --label "124 de_fl3d_ir_bh_REPAIRit=REPAIRit" \
    --label "123 de_fl3d_ir_bh_StabIR=StabIR"
```

This writes `edge_sharpness_boxplot.png/.pdf` next to `summary.csv` (change with `-o`).
From Python: `edge_sharpness.boxplot_edge_sharpness(summary_csv, out_path, labels)`.

## Outputs

```
<out>/
  summary.csv                    one row per image: n segments, n valid, mean/std/median (mm)
  <image name>/
    points.json                  your clicks (voxel coordinates)
    segments.csv                 one row per segment: coordinates, valid/reason, fit parameters, R², 20-80 % (mm)
    summary.json
    profiles/sliceSSS_segKK_ok.png        pixels along the line + sigmoid fit + 20-80 % band
    profiles/sliceSSS_segKK_rejected.png  same plot, with the rejection reason in red
    overview/sliceSSS.png        slice with all its segments (green = valid, red = rejected)
```

Slice and segment numbers start at 1. Coordinates in `points.json` and `segments.csv` are voxel
indices `(i, j)` in the slice plane. Images are displayed rotated by 180° and flipped left-right
(use `--raw-orientation` to turn this off); this is display-only and does not change the saved
coordinates.
The aspect ratio is taken from the pixel spacing.
