# Georeference

`geotrax georeference` is stage 2. It registers the video's stabilization reference frame against a north-up orthophoto of the same location, maps every stabilized track point through that homography, and writes a per-vehicle CSV with orthophoto-pixel, local-CRS and WGS84 coordinates, real-world dimensions, speed, acceleration, and (with a segmentation file) road section and lane. It needs the tracks from [extract](extract.md).

<figure markdown="span">
  [![The georeferencing steps on the sample video: the reference frame is matched to the master frame, the master frame to the orthophoto, and orthophoto pixels are converted to world coordinates](../images/georeference/georeferencing_illustration.webp)](../images/georeference/georeferencing_illustration.webp)
  <figcaption>Georeferencing the sample video. <b>1</b>: the video's reference frame is registered to the location's master frame, for every video. <b>2</b>: the master frame is registered to the north-up orthophoto once per location, and the result is cached. Together the two homographies map every stabilized track point to orthophoto pixels. <b>3</b>: the orthophoto parameters convert those pixels to latitude and longitude, and from there to local coordinates. The lines are a sample of the RANSAC inliers, the boxes are the default model's detections, and one bus is followed through every step. Select the image for full size.</figcaption>
</figure>

## Examples

```bash
# Orthophotos from a given folder (master frames and segmentations from its sub-folders)
geotrax georeference path/to/video.mp4 -orf path/to/orthophotos

# A custom master-frames folder, recomputing the cached master -> orthophoto homography
geotrax georeference path/to/video.mp4 -mf path/to/master_frames --recompute

# A custom segmentation folder, and orthophoto parameters from a text file
geotrax georeference path/to/video.mp4 -osf path/to/segmentations --geo-source text-file

# GeoTIFF metadata as the parameter source, without master frames
geotrax georeference path/to/video.mp4 --geo-source metadata-tif --no-master

# A different feature detector for the registration
geotrax georeference path/to/video.mp4 -orf path/to/orthophotos --geo-detector sift
```

## Inputs

Each video is tied to its assets by its **location ID**, the leading letters of its filename (`A1.mp4` → `A`):

| Asset | Required | Default location | Flag |
|---|---|---|---|
| Orthophoto `A.png` plus its parameters (`A.txt`, or a georeferenced `A.tif`) | yes | `ORTHOPHOTOS/` next to the `PROCESSED/` folder that holds the video | `--ortho-folder`, `-orf` |
| Master frame `A.png` | unless `--no-master`; a missing one stops the run | `<ortho-folder>/master_frames/` | `--master-folder`, `-mf` |
| Lane and road-section polygons `A.csv` | no | `<ortho-folder>/segmentations/` | `--segmentation-folder`, `-osf` |
| Flight log `A1.csv` next to the video | no | | |

`--geo-source` picks where the orthophoto's geographic parameters come from: `metadata-tif` (a georeferenced GeoTIFF), `text-file` (`A.txt`), or `center-text-file` (a shared `ortho_parameters.txt` plus a per-location `A_center.txt`); by default the source is detected from the files present. With a flight log, every row also gets a timestamp. What goes into each of these files, and how to prepare them for a new location, is described in [Your own data](own-data.md); the sample data and how to obtain the full Songdo assets are in [data/README.md](https://github.com/rfonod/geo-trax/blob/main/data/README.md).

Two coordinate systems are involved. The orthophoto's georeferencing must be in [`georef.transformation.source_crs`](../reference/config/georef.md#georef.transformation.source_crs), WGS84 by default, since `Latitude` and `Longitude` are computed directly from it. Local coordinates are written in [`target_crs`](../reference/config/georef.md#georef.transformation.target_crs), and speeds, accelerations and vehicle dimensions are measured in it. Georeferencing checks both: it stops when the orthophoto parameters are not degrees although `source_crs` is geographic, or when `target_crs` is not projected in metres, and warns when `source_crs` is projected or `target_crs` distorts distances at the site by more than 1%.

!!! warning "The default `target_crs` suits South Korea only"
    The shipped `target_crs` is EPSG:5186, the Korean CRS of the Songdo experiment. Elsewhere it stretches every distance, and with it the speeds, accelerations and dimensions: a true 10 m measures 12.8 m in Vienna and 15.2 m in Los Angeles. Set a projected CRS for your area, such as its UTM zone ([details](own-data.md#settings-to-adapt)). geo-trax measures the CRS's distortion at each location and warns, naming the UTM zone, when it exceeds 1%.

## Master frames

When georeferencing, geo-trax can route each video's homography through a shared *master frame* per location ID. A master frame is a high-quality, near-nadir BEV frame chosen once per location (see [`tools/find_master_frames.py`](https://github.com/rfonod/geo-trax/blob/main/tools/find_master_frames.py)) and used instead of registering every video's reference frame directly against the orthophoto. The mapping is split into two homographies, steps 1 and 2 in the figure above:

- `reference → master`, recomputed for every video;
- `master → orthophoto`, computed **once per location ID and cached** next to the master frame.

This gives two benefits:

- **Speed**: the expensive cross-domain `master → orthophoto` registration runs once and is reused across every drone and flight at that location, instead of once per video.
- **Consistency and robustness**: every video is matched against the *same* master frame. This same-modality BEV-to-BEV registration is far more reliable than a direct BEV-to-orthophoto match, so trajectories from different drones, altitudes and viewpoints resolve into one coherent coordinate system.

The cache is `<location>_registration.json` (with [refinement](#registration-accuracy), the default since v1.8.0) or `<location>.txt` (with `--no-geo-refine`, the format of earlier versions). Neither overwrites the other, so a `.txt` file shipped with a dataset such as Songdo Traffic stays as it is. The cache is validated by hashes of the master image, the orthophoto and the [`georef.matching`](../reference/config/georef.md#georefmatching) settings (the JSON file also by the `refinement` and `distortion` settings), so it is recomputed when any of them changes. The exceptions are `gpu`, `gpu_device_id` and `device`, which only choose where the matching runs, so switching machines or devices reuses the cache. The cache is written next to the master frame, so that folder must be writable.

Master frames are enabled by default, and a missing master frame stops georeferencing with an error. Without master frames, pass `--no-master` to register each video's reference frame directly against the orthophoto; to create them, see [Your own data](own-data.md#master-frames). `--recompute` forces the cached `master → orthophoto` homography to be recomputed.

## Reference frame

The georeferencing anchor must be the same frame stabilization used. By default geo-trax reads it from the run metadata that `extract` wrote, so nothing needs setting. Passing `--ref-frame` overrides it, with a warning if it disagrees with the recorded anchor.

## Registration settings

The registration defaults to RootSIFT (`rsift`) rather than the ORB used for stabilization: matching a drone frame against an orthophoto crosses years, seasons and lighting, which is much harder than matching consecutive video frames. Matching parameters live in [`georef.matching`](../reference/config/georef.md#georefmatching) and kinematic smoothing in [`georef.filtering`](../reference/config/georef.md#georeffiltering). The detector can be changed with `--geo-detector`; read [Feature detectors](feature-detectors.md) first, since most learned detectors cannot handle the arbitrary rotation between a drone frame and a north-up orthophoto. The registration can be CUDA-accelerated with `--geo-gpu` (ORB only; see [GPU acceleration](gpu.md)).

## Registration accuracy

Each registration maps one image onto another with a homography, which is exact only for a flat scene seen through a distortion-free camera. Two things limit it in practice, and since v1.8.0 geo-trax addresses both and reports how well each registration is pinned down.

**Where the inliers lie.** MAGSAC++ keeps the largest consistent set of matches it finds. That set can cluster in part of the frame (one building block, one side of an intersection), and the homography is then extrapolated over the rest. On the Songdo master frames, the error of the earlier method grew with the distance from the nearest inlier: a median of 0.04 m within 10 m, 0.12 m at 10–25 m, 0.28 m at 25–50 m and 0.53 m beyond 50 m.

**Lens distortion.** A homography cannot follow radial lens distortion, which bends straight lines towards the frame edges. Some drone cameras show enough of it to move positions near the edges by a metre or more.

### Refinement

With [`georef.refinement.enabled`](../reference/config/georef.md#georef.refinement.enabled) (default `true`; `--no-geo-refine` turns it off), every registration (reference → master, master → orthophoto, or reference → orthophoto with `--no-master`) starts from stabilo's MAGSAC++ estimate and then alternates two steps over shrinking search radii ([`search_radii_pct`](../reference/config/georef.md#georef.refinement.search_radii_pct), in percent of the source frame's width, so the same defaults suit HD, 4K or 8K footage; 46, 19 and 10 px on a 4K frame):

1. **Guided matching.** Every keypoint of the source image is mapped through the current model, and matched to the destination keypoint with the closest descriptor near that position, if it passes a ratio test ([`guided_ratio`](../reference/config/georef.md#georef.refinement.guided_ratio)). A search window this small finds many correct matches the global matching missed, all over the frame.
2. **Robust refit.** The homography, and optionally the lens distortion, is refitted to those matches with a soft-L1 loss, so mismatches and features with their own parallax (rooftops, trees) carry little weight.

The final inliers are the guided matches within [`threshold_px`](../reference/config/georef.md#georef.refinement.threshold_px) of the model (by default the RANSAC threshold). Refinement needs descriptors, so with the detector-free `loftr` it only refits over the matches stabilo found.

### Lens distortion

The distortion model is radial, about the frame centre:

```text
q_u = q · (1 + k1 · r² + k2 · r⁴)
```

where `q` is a pixel position relative to the frame centre in units of half the frame width, `r = |q|`, and `q_u` the undistorted position the homography is applied to. A negative `k1` is barrel distortion. The coefficients are estimated together with each refined registration, for the camera of the source image: the orthophoto has no lens distortion, and the master frame has none once its own distortion is removed. So the master frame's camera is estimated in the master → orthophoto step and the video's camera in the reference → master step, with no calibration and no list of which drone took which video.

[`georef.distortion.mode`](../reference/config/georef.md#georef.distortion.mode) (`--geo-distortion`) chooses how:

- `none`: a plain homography.
- `estimate`: always fit `k1` and `k2`.
- `auto` (default): fit them, and keep them only when they lower the truncated residual score by at least [`min_improvement`](../reference/config/georef.md#georef.distortion.min_improvement) and the inliers span at least [`min_hull_share`](../reference/config/georef.md#georef.distortion.min_hull_share) of the frame, since distortion is pinned down at the edges. Locations without noticeable distortion keep a plain homography.

In either mode, a fit that would shift the frame corners by more than 10% of half the frame width is not a plausible lens and is dropped with a warning. The log line of each registration reports the outcome, for example `radial k1=-0.04008, k2=+0.02200 (radial term kept: score improves 18.6%)`.

Stabilization still maps every frame to the reference frame with a homography on distorted pixels. For a hovering drone the frames differ by a small motion, so the distortion largely cancels between them; the correction is applied to the stabilized positions, in the reference frame.

### Coverage check

Every registration reports where its inliers lie, at INFO level, and warns when they cover too little of the source frame:

- the share of the frame inside the convex hull of the inliers (warning below [`warn_hull_share`](../reference/config/georef.md#georef.coverage.warn_hull_share));
- the share of grid cells, [`grid`](../reference/config/georef.md#georef.coverage.grid) along the longer side, holding at least [`min_points_per_cell`](../reference/config/georef.md#georef.coverage.min_points_per_cell) inliers (warning below [`warn_cell_share`](../reference/config/georef.md#georef.coverage.warn_cell_share)).

After the tracks are mapped, the share of track points farther than [`max_distance_m`](../reference/config/georef.md#georef.coverage.max_distance_m) from the nearest inlier of each registration is reported too, with a warning above [`warn_far_share`](../reference/config/georef.md#georef.coverage.warn_far_share). Those points are extrapolated. Warnings are issued once per registration and location in a run. When they appear, refinement is the first remedy; if the master frame itself does not show the approaches the videos cover, choose another one ([Your own data](own-data.md#master-frames)). A master → orthophoto homography read from a cache written before v1.8.0 carries no inliers, so its coverage of the tracks is not checked.

### Expected accuracy

Measured on the master → orthophoto registration of four Songdo Traffic locations, against several thousand matched road features each (songdo-experiment's guided matches around the published homography). Errors are medians in metres, over the whole frame and over its outer quarter (the features farthest from the frame centre).

| Location | Before v1.8.0 | v1.8.0 | Radial term (`k1`) |
|---|---|---|---|
| A (camera with strong distortion) | 0.25 / 0.48 | 0.07 / 0.15 | −0.042 |
| E | 0.12 / 0.66 | 0.10 / 0.56 | −0.011 |
| J | 0.05 / 0.11 | 0.05 / 0.06 | −0.004 |
| S | 0.06 / 0.09 | 0.05 / 0.06 | −0.005 |

At the three locations with the narrowest MAGSAC++ consensus, refinement raised the inliers from 39 to 882 (G), 373 to 2,403 (H) and 402 to 3,479 (Q), spanning 62–73% of the master frame. Registering a master frame against a 64-megapixel orthophoto takes about two to four minutes on a laptop CPU, nearly all of it feature detection, which refinement does not repeat; the refinement adds a few seconds and runs once per location, since the result is cached. The reference → master step is repeated for every video and adds a few seconds there too.

These are registration errors on the ground plane. Vehicle positions add the stabilization error and the parallax of the vehicle's own height: a box is drawn around the vehicle's top, which the drone sees displaced away from the point below it, by more for taller vehicles and for vehicles farther from that point.

### Compatibility with earlier versions

Positions change relative to earlier versions, by up to about a metre near the frame edges where a location was affected. The version used for the geo-trax paper and the Songdo Traffic dataset is pinned, so published results stay reproducible with it. `--no-geo-refine` (or `refinement.enabled: false`) reproduces the method of v1.7.0 and reads and writes the same `<location>.txt` cache.

## Outputs

Written to the same output folder as the tracks (default `results/`).

### Trajectories: `video_file.csv`

One row per vehicle per frame (`<stem><georeferenced_postfix>.csv`):

```text
Vehicle_ID, [Timestamp,] Frame_Number, Ortho_X, Ortho_Y, Local_X, Local_Y, Latitude, Longitude, Vehicle_Length, Vehicle_Width, Vehicle_Class, Vehicle_Speed, Vehicle_Acceleration, Road_Section, Lane_Number, Visibility[, Is_Interpolated]
```

- `Vehicle_ID`: unique vehicle identifier.
- `Timestamp`: frame time (`YYYY-MM-DD HH:MM:SS.ms`); present only when a flight-log CSV with timestamps sits next to the video.
- `Frame_Number`: video frame index of the row.
- `Ortho_X`, `Ortho_Y`: vehicle center in orthophoto pixels.
- `Local_X`, `Local_Y`: vehicle center in [`target_crs`](../reference/config/georef.md#georef.transformation.target_crs) (EPSG:5186 by default).
- `Latitude`, `Longitude`: vehicle center in WGS84.
- `Vehicle_Length`, `Vehicle_Width`: estimated dimensions in meters, one value per vehicle; empty when no estimate could be made.
- `Vehicle_Class`: 0 car (including vans), 1 bus, 2 truck, 3 motorcycle.
- `Vehicle_Speed`: speed in km/h, smoothed by [`georef.filtering`](../reference/config/georef.md#georeffiltering).
- `Vehicle_Acceleration`: acceleration in m/s².
- `Road_Section`, `Lane_Number`: road segment and lane; empty without a segmentation file, or outside every lane polygon.
- `Visibility`: `1` when the bounding box lies inside the frame, more than [`visibility_margin`](../reference/config/georef.md#georef.filtering.visibility_margin) pixels from every edge; `0` when the vehicle is partly out of view.
- `Is_Interpolated` (optional): present when extraction ran with `--interpolate`; `1` marks a row interpolated to fill a frame gap.

Speed and acceleration are measured only on rows that were detected (not interpolated) with `Visibility` 1, since a box cut by the frame edge shifts the vehicle's apparent center. They are empty on every other row, at the start of each vehicle's measured trajectory (speed needs two points, acceleration three), and for vehicles with fewer than three measured rows.

Trajectories with fewer than [`georef.filtering.min_traj_length`](../reference/config/georef.md#georef.filtering.min_traj_length) points are dropped; with `--interpolate`, only detected points count. The CSV is written last, after the homography, so its presence marks a finished run.

### Georeferencing transform: `video_file_geo_transf.txt`

The 3 × 3 homography from the video's reference frame to the orthophoto, as nine comma-separated values:

```text
h11, h12, h13, h21, h22, h23, h31, h32, h33
```

When a radial term was estimated for the video's camera, the homography applies to undistorted reference-frame pixels, and a `#` comment line after it records `k1`, `k2` and the frame size; `numpy.loadtxt` skips it. Apply [`undistort_points`](../reference/api/registration.md#geotrax.utils.registration.undistort_points) before the homography, or use [`PlanarModel`](../reference/api/registration.md#geotrax.utils.registration.PlanarModel).

!!! note "Reproducibility"
    Video decoding can differ between FFmpeg versions bundled with different OpenCV builds, which can shift frame extraction and so the georeferencing result. For identical outputs across machines, keep the OpenCV and FFmpeg versions the same.

All options are in the [CLI reference](../reference/cli/georeference.md).
