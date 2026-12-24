# Tiled inference

Tiled inference runs the detector on overlapping windows of each frame instead of on the whole frame, then merges the windows' detections before the per-class thresholds and the tracker see them. It recovers vehicles that are too small in the whole frame, such as 4K footage taken from higher than the model was trained for, at a cost that grows with the number of windows: nine windows per frame take about nine times as long to detect.

geo-trax uses the [native tiling of Ultralytics](https://docs.ultralytics.com/guides/high-resolution-tiling/), so tiling needs no extra package and works with every model, tracker and setting that whole-frame detection works with. If you used the SAHI sliced inference of earlier versions, see [Moving from SAHI](#moving-from-sahi).

<figure markdown="span">
  [![Three copies of a 4K frame: without windows, with four overlapping windows of 2560 by 1440 pixels, and with nine overlapping windows of 1920 by 1080 pixels; darker areas are covered by more windows](../images/tiling/windows.webp)](../images/tiling/windows.webp)
  <figcaption>Windows on a 4K frame with the default overlap of 0.5. Darker areas are seen by more than one window. Every window is resized to 1920 px for the detector, so smaller windows show the vehicles larger. Select the image for full size.</figcaption>
</figure>

## Usage

Turn it on for one run, on `extract` or `batch`, by giving the window size in source pixels (height, then width):

```bash
geotrax extract video.mp4 --tile 1080 1920     # 4K from about 300 m
geotrax batch path/to/PROCESSED/ --tile 1080 1920 --no-geo
```

or permanently with [`ultralytics.tile`](../reference/config/ultralytics.md#ultralytics.tile) in a copied config. `--tile 1280` gives square windows, a bare `--tile` windows of `ultralytics.imgsz`, and `--no-tile` turns tiling off again. The tracks file has the same format either way.

## When tiling helps

The detector resizes whatever it is given, a whole frame or a window, to `ultralytics.imgsz` (1920 by default), and it detects best when vehicles then have the size they had in its training data. The default model was trained on 4K footage from 140 to 150 m resized to 1920 px, where one input pixel covers about 0.11 m of ground, so a 1920 px input covers about 210 m. That gives a rule for the default model: **use windows about 210 m of ground wide**, that is, `imgsz` × 0.11 m ÷ the footage's GSD in meters per pixel.

| Footage | GSD | Frame width on the ground | Window for the default model |
|---|---|---|---|
| 4K, 140 to 150 m | 0.055 m/px | 210 m | no tiling: the whole frame is the window |
| 4K, about 300 m | 0.11 m/px | 420 m | `--tile 1080 1920` (3 × 3 windows) |
| 4K, about 220 m | 0.08 m/px | 310 m | `--tile 1440 2560` (2 × 2 windows) |

Tiling pays off when the whole frame has to be shrunk to fit `imgsz` and the vehicles end up smaller than the model knows them; each window keeps the source pixels that shrinking throws away. It is not a general improvement. With windows smaller than the rule gives, vehicles reach the detector *larger* than in training, and the model grows less sure of the smallest ones. Windows smaller than `imgsz` are enlarged to it, which adds no detail the footage does not have. For another model, use the ground width of its own training inputs.

Measured on 102 frames from six of the sample videos (4K, 140 to 150 m), against the whole-frame detections at full resolution:

| Footage | Mode | Cars | Buses | Trucks | Motorcycles |
|---|---|---|---|---|---|
| as recorded (the model's own scale) | `--tile 1080 1920` | 8018 of 8027 | 413 of 413 | 360 of 360 | 227 of 246 |
| 4K mosaics of frames shrunk by half (vehicles as from about 290 m) | whole frame | 98% | 100% | 97% | 36% |
| | `--tile 1080 1920` | 99% | 100% | 100% | 93% |

On footage at the model's own scale, the 1080 × 1920 windows show vehicles at twice their trained size: no bus or truck was lost, but 19 motorcycles fell below `conf` 0.25 (most kept a box at 0.01 to 0.25). On footage with vehicles half that size, the same windows bring motorcycle recall from 36% back to 93%.

## Window grid

Ultralytics steps across the frame by the window size times `1 - tile_overlap` and aligns the last row and column with the frame edge. Number of windows per 4K frame (3840 × 2160):

| Window (h × w) | `tile_overlap` | Grid | Windows | Smallest overlap (rows / columns) |
|---|---|---|---|---|
| 1080 × 1920 | 0.5 (geo-trax default) | 3 × 3 | 9 | 540 / 960 px |
| 1080 × 1920 | 0.2 (Ultralytics default) | 3 × 3 | 9 | 216 / 384 px |
| 1440 × 2560 | 0.5 or 0.2 | 2 × 2 | 4 | 720 / 1280 px |
| 1215 × 2160 | 0.5 | 3 × 3 | 9 | 607 / 1080 px |
| 1215 × 2160 | 0.2 | 2 × 2 | 4 | 270 / 480 px |

Because the last window is aligned with the frame edge, the actual overlap is often larger than `tile_overlap`, and a larger value often adds no windows. When it does, as for 1215 × 2160 windows, lower it.

## Large vehicles and the overlap

Tiling has no extra pass over the whole frame, so a vehicle is detected whole only if some window contains it whole. A vehicle no longer than the smallest overlap always is. Windows sized by the rule above overlap by at least 0.2 × 119 m ≈ 24 m of ground even at Ultralytics' 0.2, longer than any bus. geo-trax ships `tile_overlap: 0.5` as a margin for windows smaller than the rule gives, since it adds no windows to the 1080 × 1920 grid on 4K.

On 26 of the sample videos (every fifth frame, 570,000 whole-frame boxes at 140 to 150 m, where buses and trucks reach about 270 px), no box crossed a seam of 1080 × 1920 windows so that no window held it whole, at 0.2 or at 0.5. With 640 px windows, 0.2 cut 621 bus and 62 truck boxes, and 0.5 none.

When windows overlap, Ultralytics drops a box cut by a window edge if another window sees the same vehicle away from its edges, and keeps a cut box that no whole detection covers by more than half, so that a vehicle seen only in pieces is not lost. It does not join pieces: for vehicles longer than the overlap, raise `tile_overlap` or the window size. On 4K footage, `--set tile_overlap=0.6` gives a 4 × 4 grid of 1080 × 1920 windows (16 instead of 9) that overlap by at least 648 / 1152 px.

## Merging

The detections of all windows are merged by non-maximum suppression with `ultralytics.iou`, `agnostic_nms` and `max_det`, the same settings as whole-frame detection: of two overlapping boxes, the more confident one is kept as predicted. The kept box matters in geo-trax: its size feeds the vehicle [dimension estimates](extract.md), and its center the trajectory.

## Speed

On an Apple M5 Pro GPU (`mps`), detection alone on a 4K frame took 0.035 s for the whole frame and 0.30 s for nine 1080 × 1920 windows. `ultralytics.batch` sets how many windows are inferred together; the configs ship `batch: 8` (it is also a training setting), so nine windows take two passes. `--set batch=9` made no difference on that GPU; it may on a CUDA GPU with memory to spare.

With `ultralytics.device` left empty, detection runs on a CUDA GPU when there is one, otherwise on Apple's GPU (`mps`) when there is one, and otherwise on the CPU. Ultralytics itself never picks `mps`; geo-trax does, because on the CPU nine windows took over 4 s per 4K frame. Set `--set ultralytics.device=cpu` to keep detection on the CPU.

## Everything else works as without tiling

Tiling runs inside the Ultralytics predictor, before the per-class thresholds of [`extraction.class_conf`](../reference/config/extraction.md#extraction.class_conf) and the tracker, so every tracker (including `tracktrack`), ReID with `model: auto`, RT-DETR models, `classes`, `conf` and multi-GPU `device` lists work as they do on whole frames.

## Moving from SAHI

Up to v1.6, tiled detection used the optional [SAHI](https://github.com/obss/sahi) package. The old settings are still read and mapped to the new ones, with a warning, until v2.0.0:

| Before 1.7.0 | Now |
|---|---|
| `--sahi` / `--no-sahi` | `--tile H W` / `--no-tile` (`--sahi` still works and means `--tile 1080 1920`) |
| `extraction.sahi.enable: true` | `ultralytics.tile: [1080, 1920]` |
| `slice_height`, `slice_width` | `ultralytics.tile: [h, w]` |
| `overlap_height_ratio`, `overlap_width_ratio` | `ultralytics.tile_overlap` (one fraction for both) |
| `perform_standard_pred` | none; keep vehicles whole with the overlap instead |
| `postprocess_type`, `postprocess_match_metric`, `postprocess_match_threshold` | none; NMS with `ultralytics.iou` |
| `class_agnostic` | `ultralytics.agnostic_nms` |
| the `sahi` install extra | not needed |

An old config's `extraction.sahi` block becomes `tile: [slice_height, slice_width]` when it was enabled. Its overlap is carried over only if it had turned the whole-frame pass off, since with that pass on, which was the default, the pass was what kept large vehicles whole. Delete the block once the config is updated.

Detections differ from those of SAHI mode in two ways.

**No whole-frame pass.** SAHI's whole-frame pass also kept every vehicle the model finds at its trained scale, so with the default model on footage from 140 to 150 m it looked harmless; tiling without that pass loses some motorcycles there (see [When tiling helps](#when-tiling-helps)). If SAHI was on for such footage, turn tiling off; if it was on for footage from higher up, size the windows by the [rule above](#when-tiling-helps).

**Another way of merging.** SAHI's default merge (`GREEDYNMM` on intersection over the smaller box) replaced overlapping boxes by their union. That joined pieces of one vehicle but also enlarged boxes that were offset by a few pixels: on the frames measured above, SAHI's boxes had 2 to 3% more area than the whole-frame boxes of the same vehicles (median), tiled boxes 0 to 2% less. SAHI was also slower, at 0.40 s per 4K frame against 0.30 s for the same nine windows.

## Limitations

- The cost grows with the number of windows: halving both window dimensions roughly quadruples it.
- Windows smaller than the model's training scale make small vehicles look larger than the model knows them and can lower their confidence.
- Each window sees only its part of the frame. That rarely matters for bird's-eye view vehicles, which are small relative to a window, but it is why vehicles longer than the overlap can be split.
