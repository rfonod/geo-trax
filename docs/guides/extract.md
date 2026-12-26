# Extract

`geotrax extract` is stage 1. It detects vehicles in every frame with YOLO, links the detections into tracks with the selected multi-object tracker, and stabilizes the tracks by registering each frame to a fixed reference frame with [Stabilo](https://github.com/rfonod/stabilo). It also estimates each vehicle's length and width in pixels. The output is in image coordinates; [georeferencing](georeference.md) turns it into real-world coordinates.

## Examples

```bash
# Default settings
geotrax extract path/to/video.mp4

# Only the first two vehicle classes (car, bus), with a locally copied config
geotrax extract path/to/video.mp4 -c default_copy.yaml --classes 0 1

# Skip the first 100 frames and stop after frame 500
geotrax extract path/to/video.mp4 --cut-frame-left 100 --cut-frame-right 500

# Rename the class labels (overrides the model's own names)
geotrax extract path/to/video.mp4 -cn 0=vehicle 1=bus 2=truck 3=bike

# Fill per-track detection gaps with linear interpolation
geotrax extract path/to/video.mp4 --interpolate

# Tiled inference for 4K footage from about 300 m: 1080 x 1920 windows (3 x 3)
geotrax extract path/to/video.mp4 --tile 1080 1920
```

## What controls what

| Concern | Where |
|---|---|
| Detection model | `--model`, or [`extraction.model`](../reference/config/extraction.md#extraction.model): a local `.pt` path or an `hf://<org>/<repo>/<file>.pt` reference ([details](detection-tracking.md#detection-model)) |
| Classes | `--classes` to filter, `--class-names` to rename ([details](detection-tracking.md#classes)) |
| Detection thresholds | `--conf`, or [`ultralytics`](../reference/config/ultralytics.md); per class with [`extraction.class_conf`](../reference/config/extraction.md#extraction.class_conf) ([details](detection-tracking.md#confidence-thresholds)) |
| Tracker | [`tracker.active`](../reference/config/tracker.md#tracker.active), and that tracker's block in `tracker` ([comparison](detection-tracking.md#trackers)) |
| Stabilization | [`stabilo`](../reference/config/stabilo.md); the detector with `--stab-detector` (see [Feature detectors](feature-detectors.md)) |
| Short tracks | [`extraction.min_track_length`](../reference/config/extraction.md#extraction.min_track_length) (no flag; use `--set min_track_length=5`) |
| Dimension estimation | [`extraction.dimension_estimation`](../reference/config/extraction.md#extractiondimension_estimation), including the ground sample distance `gsd` |

The `gsd` default (0.0545 m/px) matches a DJI Mavic 3 at 140 to 150 m and 4K; re-tune it for other altitudes or cameras, as described in [Your own data](own-data.md#settings-to-adapt).

The stabilization reference frame is the first processed frame, `cut_frame_left`. It is recorded in the run metadata, and [georeferencing](georeference.md) and [visualization](visualize.md) read it from there, so they stay consistent with the stabilized coordinates even if they run with a different frame range. A range that contains no frame of the video is an error.

## Outputs

For an input `video_file.mp4`, the outputs go to `results/` next to the video by default. The folder (`--output-folder`) and every filename postfix are set in the [`output`](../reference/config/output.md) section.

### Tracks: `video_file.txt`

One row per vehicle per frame (`<stem><tracks_postfix>.txt`):

```text
75,65,2197.51,1282.97,207.577,54.0841,2198.55,1284.85,207.693,54.2123,1,0.890405,205.866,52.9758
```

| Column | Name | Meaning |
|---|---|---|
| 1 | `frame_id` | Frame number, from 0 |
| 2 | `vehicle_id` | Vehicle identifier, from 1, unique within the video |
| 3–6 | `x_c`, `y_c`, `w`, `h` | Center and size of the detection box in the original frame, in pixels |
| 7–10 | `x_c`, `y_c`, `w`, `h` (stabilized) | The same box in the reference frame, with the drone's motion removed |
| 11 | `class_id` | `0` car (including vans), `1` bus, `2` truck, `3` motorcycle |
| 12 | `confidence` | Detection confidence, 0 to 1 |
| 13–14 | `vehicle_length`, `vehicle_width` | Estimated vehicle size in pixels, one value per vehicle; `nan` when no estimate could be made, e.g. for a track close to the frame edge or a vehicle that only drives diagonally across the frame |
| 15 | `is_interpolated` | Only with `--interpolate`: `0` for a real detection, `1` for a row filled in between detections |

<figure markdown="span">
  [![The same turning car twice: on the left with its axis-aligned detection box, center, width and height; on the right with a rotated rectangle showing its estimated length and width](../images/extract/box_and_size.webp)](../images/extract/box_and_size.webp)
  <figcaption>A turning car of the sample clip. Its detection box measures 66 × 56 px, the car itself about 67 × 33 px. For a moving vehicle, length and width are therefore estimated only from frames in which it drives nearly parallel to an edge of the frame, where the box fits it.</figcaption>
</figure>

With `--interpolate`, gaps longer than the active tracker keeps a lost track (its `track_buffer` in frames, or `max_age` in seconds) are left unfilled, since the tracker would not have kept the ID across a longer occlusion.

Each track has a single class, chosen by a confidence-weighted vote over its detections, so a track can hold rows whose own detection was another class.

### Stabilization transforms: `video_file_vid_transf.txt`

One 3 × 3 homography per frame (`<stem><stab_transform_postfix>.txt`):

```text
frame_id, h11, h12, h13, h21, h22, h23, h31, h32, h33
```

Each matrix maps frame `frame_id` to the reference frame. The first row is frame `cut_frame_left + 1`, since the reference frame itself has no transform.

### Run metadata: `video_file.yaml`

A record of the run (geo-trax version, time, source video, config file, model and class names) and of every setting as the run used it, with all CLI flags and `--set` overrides applied, so it records the run rather than the file it started from. See [What a run records](configuration.md#what-a-run-records).

A tracking or saving failure leaves no tracks file and makes `extract` exit with status 1, so `batch` never treats a failed run as done. A video in which nothing was detected also leaves no tracks file, but `extract` exits with status 0 and the run metadata records zero vehicles; `batch`, `georeference` and `visualize` then treat the video as done, with nothing to process. Georeferenced results that an earlier run left for it are removed, so plots and aggregated datasets cannot go on using them. All options are in the [CLI reference](../reference/cli/extract.md).
