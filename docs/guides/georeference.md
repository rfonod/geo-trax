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

Two coordinate systems are involved. The orthophoto's georeferencing must be in [`georef.transformation.source_crs`](../reference/config/georef.md#georef.transformation.source_crs), WGS84 by default, since `Latitude` and `Longitude` are computed directly from it. Local coordinates are written in [`target_crs`](../reference/config/georef.md#georef.transformation.target_crs), and speeds, accelerations and vehicle dimensions are measured in it. Georeferencing checks both: it stops when the orthophoto parameters are not degrees although `source_crs` is geographic, or when `target_crs` is not projected in meters, and warns when `source_crs` is projected or `target_crs` distorts distances at the site by more than 1%.

!!! warning "The default `target_crs` suits South Korea only"
    The shipped `target_crs` is EPSG:5186, the Korean CRS of the Songdo experiment. Elsewhere it stretches every distance, and with it the speeds, accelerations and dimensions: a true 10 m measures 12.8 m in Vienna and 15.2 m in Los Angeles. Set a projected CRS for your area, such as its UTM zone ([details](own-data.md#settings-to-adapt)). geo-trax measures the CRS's distortion at each location and warns, naming the UTM zone, when it exceeds 1%.

## Master frames

A master frame is one sharp drone frame per location, looking straight down, that all videos of the location share. Instead of registering every video's reference frame directly against the orthophoto, geo-trax goes through the master frame, in steps 1 and 2 of the figure above:

- `reference → master`, recomputed for every video;
- `master → orthophoto`, computed **once per location ID and cached** next to the master frame.

This gives two benefits:

- **Speed**: the slow registration to the orthophoto runs once and is reused for every drone and flight at that location, instead of once per video.
- **Consistency and robustness**: two drone frames are far easier to match than a drone frame and an orthophoto, and since every video is matched to the *same* frame, trajectories from different drones, altitudes and viewpoints end up in one coherent coordinate system.

Master frames are enabled by default, and a missing master frame stops georeferencing with an error. Without master frames, pass `--no-master` to register each video's reference frame directly against the orthophoto; to create them, see [Your own data](own-data.md#master-frames).

### The registration cache

The `master → orthophoto` registration is stored next to the master frame, so that folder must be writable:

- `<location>_registration.json`, with [refinement](accuracy.md#refinement) (the default);
- `<location>.txt`, with `--no-geo-refine`.

Neither overwrites the other, so a `.txt` file shipped with a dataset such as Songdo Traffic stays as it is.

The cache is recomputed on its own when the master frame, the orthophoto or the [`georef.matching`](../reference/config/georef.md#georefmatching) settings change; the JSON file also when the `refinement` or `distortion` settings or the segmentation file change. The settings `gpu`, `gpu_device_id` and `device` only choose where the matching runs, so switching machines or devices reuses it. `--recompute` forces a new registration.

## Reference frame

The frame that is registered must be the one the tracks were stabilized against. geo-trax reads it from the run metadata that `extract` wrote, so nothing needs setting. `--ref-frame` overrides it, with a warning if it disagrees with the recorded frame.

## Registration settings

The registration defaults to RootSIFT (`rsift`) rather than the ORB used for stabilization: matching a drone frame against an orthophoto crosses years, seasons and lighting, which is much harder than matching consecutive video frames. Matching parameters live in [`georef.matching`](../reference/config/georef.md#georefmatching) and kinematic smoothing in [`georef.filtering`](../reference/config/georef.md#georeffiltering). The detector can be changed with `--geo-detector`; read [Feature detectors](feature-detectors.md) first, since most learned detectors cannot handle the arbitrary rotation between a drone frame and a north-up orthophoto. The registration can be CUDA-accelerated with `--geo-gpu` (ORB only; see [GPU acceleration](gpu.md)).

## Registration accuracy

Each registration is refined over the whole frame, corrected for lens distortion where that improves the fit, and, where the location has a [segmentation file](own-data.md#lane-segmentation), fitted to the features on the road. On average over the 20 Songdo locations, road features then land 0.10 m (median) from where the orthophoto shows them, and 0.14 m in the outer quarter of the frame.

Two things tell you how far to trust the positions at your own locations:

- **Warnings.** geo-trax reports where the inliers of each registration lie, and warns when they cover too little of the frame or when many track points are far from any of them.
- **A map per location.** `geotrax accuracy path/to/ORTHOPHOTOS` draws which parts of the road are registered well and which are extrapolated.

[Registration accuracy](accuracy.md) explains the method and its settings, the [accuracy report](accuracy.md#accuracy-report), and what the numbers mean.

### Expected accuracy

The [measurements](accuracy.md#expected-accuracy) against the orthophoto and against a probe vehicle, for this version and for the one used in the paper, are on the accuracy page. If you compare results across versions, read [Compatibility with earlier versions](accuracy.md#compatibility-with-earlier-versions) first.

## Outputs

Written to the same output folder as the tracks (default `results/`). The trajectory CSV has the name of the video's flight log, so with the video's own folder as output folder (`--output-folder .`) the command stops instead of overwriting the log; set [`output.georeferenced_postfix`](../reference/config/output.md#output.georeferenced_postfix) (e.g. `--set georeferenced_postfix=_geo`) to keep both there.

### Trajectories: `video_file.csv`

One row per vehicle per frame (`<stem><georeferenced_postfix>.csv`):

```text
Vehicle_ID,Timestamp,Frame_Number,Ortho_X,Ortho_Y,Local_X,Local_Y,Latitude,Longitude,Vehicle_Length,Vehicle_Width,Vehicle_Class,Vehicle_Speed,Vehicle_Acceleration,Road_Section,Lane_Number,Visibility
65,2022-10-07 17:52:16.002,75,5517.3,2844.7,170166.79,532230.59,37.3889338,126.6631162,11.52,2.96,1,29.2,-0.18,1_2,5,1
```

| Column | Unit | Meaning |
|---|---|---|
| `Vehicle_ID` | | Vehicle identifier, unique within the video |
| `Timestamp` | | Date and time of the frame (`YYYY-MM-DD HH:MM:SS.ms`); the column exists only when a [flight log](own-data.md#flight-logs) sits next to the video |
| `Frame_Number` | | Video frame of the row, from 0 |
| `Ortho_X`, `Ortho_Y` | px | Vehicle center on the orthophoto |
| `Local_X`, `Local_Y` | m | Vehicle center in [`target_crs`](../reference/config/georef.md#georef.transformation.target_crs) (EPSG:5186 by default) |
| `Latitude`, `Longitude` | ° | Vehicle center in WGS84 |
| `Vehicle_Length`, `Vehicle_Width` | m | Estimated size, one value per vehicle; empty when no estimate could be made |
| `Vehicle_Class` | | `0` car (including vans), `1` bus, `2` truck, `3` motorcycle |
| `Vehicle_Speed` | km/h | Speed, smoothed as set in [`georef.filtering`](../reference/config/georef.md#georeffiltering) |
| `Vehicle_Acceleration` | m/s² | Change of the smoothed speed; negative when braking |
| `Road_Section`, `Lane_Number` | | Labels from the [lane polygons](own-data.md#lane-segmentation); empty without a segmentation file or outside every polygon |
| `Visibility` | | `1` when the box lies inside the frame, more than [`visibility_margin`](../reference/config/georef.md#georef.filtering.visibility_margin) pixels from every edge; `0` when the vehicle is partly out of view |
| `Is_Interpolated` | | `1` for a row filled in between detections, `0` for a detected one; the column exists only when extraction ran with `--interpolate` |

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
