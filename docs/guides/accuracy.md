# Registration accuracy

A trajectory is only as accurate as the registration that places it on the map: the homographies from the video's reference frame to the master frame, and from there to the orthophoto. This page explains what limits them, what geo-trax does about it, how to check your own locations, and what accuracy was measured in the Songdo experiment. The [Georeference](georeference.md) guide covers the command itself.

**In short:**

- On average over the 20 Songdo locations, road features land 0.10 m (median) from where the orthophoto shows them, and 0.14 m in the outer quarter of the frame ([Expected accuracy](#expected-accuracy)).
- Positions far from any inlier are extrapolated and deserve less trust. geo-trax warns when a registration covers too little of the frame, and [`geotrax accuracy`](#accuracy-report) draws a map of it for each location.
- A [segmentation file](own-data.md#lane-segmentation) improves the registration itself, since it shows geo-trax where the road is.

geo-trax corrects each registration in three steps. All are on by default, and the defaults suit most footage:

| Step | Default | To change it |
|---|---|---|
| [Refinement](#refinement) over the whole frame | on | `--no-geo-refine`, which also turns off the two steps below |
| [Fit to the road](#fitting-to-the-road), where the location has a segmentation file | on | `--set road_only=false` |
| [Lens distortion](#lens-distortion) correction, where it improves the fit | `auto` | `--geo-distortion none` or `--geo-distortion estimate` |

## What limits a registration

A homography maps one image onto another exactly only if the scene is flat and the camera has no lens distortion. In practice, three things get in the way:

- **Uneven inliers.** The registration starts from MAGSAC++, which keeps the largest consistent set of matches it finds. That set can cluster in one part of the frame, such as one building block or one side of an intersection, and the homography is then extrapolated over the rest. The farther a position is from the nearest inlier, the larger its error tends to be ([measured](#accuracy-report)).
- **Height.** Rooftops and trees stand above the ground, so the drone sees them displaced outwards, by more towards the frame edges. A fit that follows them is off on the road.
- **Lens distortion.** Radial distortion bends straight lines towards the frame edges, which a homography cannot follow. Some drone cameras show enough of it to move positions near the edges by a meter or more.

## How geo-trax refines it

### Refinement

With [`georef.refinement.enabled`](../reference/config/georef.md#georef.refinement.enabled) (default `true`; `--no-geo-refine` turns it off), every registration (reference → master, master → orthophoto, or reference → orthophoto with `--no-master`) starts from stabilo's MAGSAC++ estimate and then alternates two steps over shrinking search radii ([`search_radii_pct`](../reference/config/georef.md#georef.refinement.search_radii_pct), in percent of the source frame's width, so the same defaults suit HD, 4K or 8K footage; 46, 19 and 10 px on a 4K frame):

1. **Guided matching.** Every keypoint of the source image is mapped through the current model, and matched to the destination keypoint with the closest descriptor near that position, if it passes a ratio test ([`guided_ratio`](../reference/config/georef.md#georef.refinement.guided_ratio)). A search window this small finds many correct matches the global matching missed, all over the frame.
2. **Robust refit.** The homography, and optionally the lens distortion, is refitted to those matches with a soft-L1 loss, so mismatches and features with their own parallax (rooftops, trees) carry little weight.

The final inliers are the guided matches within [`threshold_px`](../reference/config/georef.md#georef.refinement.threshold_px) of the model (by default the RANSAC threshold). Refinement needs descriptors, so with the detector-free `loftr` it only refits over the matches stabilo found.

### Fitting to the road

The robust loss gives rooftops and trees little weight one by one, but where they outnumber the features on the ground they still tilt the fit, and because barrel distortion pulls the other way they can hide part of it.

When the location has a [segmentation file](own-data.md#lane-segmentation), the two steps above are therefore repeated with only the matches that lie on the road, the plane the vehicles drive on ([`road_only`](../reference/config/georef.md#georef.refinement.road_only), default `true`). The road is the area of all lane polygons, widened by [`road_margin_m`](../reference/config/georef.md#georef.refinement.road_margin_m) (2 m) to take in kerbs and edge markings. It applies to both registrations: in the reference → master step, the master keypoints are placed on the orthophoto through the master → orthophoto registration to tell which are on the road.

**What it gains.** Positions follow the road surface rather than a compromise with the roofs, mostly in the outer part of the frame and most of all where the lens distorts ([Expected accuracy](#expected-accuracy)).

**What can go wrong.** The road offers far fewer features than the whole frame: lane markings, arrows, crossings, kerbs, patches. They are enough if they are spread along the roads. If they all lie in one part of the frame, because the rest is plain asphalt or has been repainted since the orthophoto was taken, a fit to them alone says little about the other part and can be off by meters there. geo-trax therefore checks each road fit:

- Where a stretch of the visible road has no inlier within 10% of the frame width, the features beside that stretch are used as well.
- The whole-frame fit is kept when the road has fewer than 50 inliers, when they span less than 10% of the frame (a single straight road, for example), when more than 20% of the visible road is still without inliers nearby, or when the whole-frame fit agrees with the features on the road just as well. In that comparison, a stretch of road without inliers counts as a complete miss, so a fit that matches one part of the road closely does not beat one that matches all of it.

These limits were tested on the 20 Songdo locations by removing road features at random or from parts of the frame. Without the checks, about half of the road fits were worse than the whole-frame fit by more than 5 cm in the outer part of the frame, some by meters; with them, 1 of 120 was, by 7 cm.

The log line of each registration (shown with `-v`) says which fit was used, for example `fitted to 582 inliers on the road` or `whole-frame fit kept: only 31 inliers on the road`. Set `road_only: false` when the polygons do not follow the visible road surface (a polygon drawn over a building brings its roof back into the fit), or to keep the method the same across locations of which only some have a segmentation file. Without a segmentation file, the setting has no effect.

### Lens distortion

The distortion model is radial, about the frame center:

```text
q_u = q · (1 + k1 · r² + k2 · r⁴)
```

where `q` is a pixel position relative to the frame center in units of half the frame width, `r = |q|`, and `q_u` the undistorted position the homography is applied to. A negative `k1` is barrel distortion. The coefficients are estimated together with each refined registration, for the camera of the source image: the orthophoto has no lens distortion, and the master frame has none once its own distortion is removed. So the master frame's camera is estimated in the master → orthophoto step and the video's camera in the reference → master step, with no calibration and no list of which drone took which video.

[`georef.distortion.mode`](../reference/config/georef.md#georef.distortion.mode) (`--geo-distortion`) chooses how:

- `none`: a plain homography.
- `estimate`: always fit `k1` and `k2`.
- `auto` (default): fit them, and keep them only when they lower the truncated residual score by at least [`min_improvement`](../reference/config/georef.md#georef.distortion.min_improvement) and the inliers span at least [`min_hull_share`](../reference/config/georef.md#georef.distortion.min_hull_share) of the frame, since distortion is pinned down at the edges. Locations without noticeable distortion keep a plain homography. The score is averaged over the cells of a grid rather than over the matches, most of which lie near the frame center, where distortion does not show. In the fit to the road, the radial term is kept unless it makes the score worse: the stricter bar guards against rooftops passing for lens distortion, and there are none on the road. `min_hull_share` applies there only if the whole-frame fit has no radial term.

In either mode, a fit that would shift the frame corners by more than 10% of half the frame width is not a plausible lens and is dropped with a warning. The log line of each registration reports the outcome, for example `radial k1=-0.04008, k2=+0.02200 (radial term kept: score improves 18.6%)`.

Stabilization still maps every frame to the reference frame with a homography on distorted pixels. For a hovering drone the frames differ by a small motion, so the distortion largely cancels between them; the correction is applied to the stabilized positions, in the reference frame.

## Checking a registration

### Coverage check

Every registration reports where its inliers lie, at INFO level, and warns when they cover too little of the source frame:

- the share of the frame inside the convex hull of the inliers (warning below [`warn_hull_share`](../reference/config/georef.md#georef.coverage.warn_hull_share));
- the share of grid cells, [`grid`](../reference/config/georef.md#georef.coverage.grid) along the longer side, holding at least [`min_points_per_cell`](../reference/config/georef.md#georef.coverage.min_points_per_cell) inliers (warning below [`warn_cell_share`](../reference/config/georef.md#georef.coverage.warn_cell_share)).

After the tracks are mapped, the share of track points farther than [`max_distance_m`](../reference/config/georef.md#georef.coverage.max_distance_m) from the nearest inlier of each registration is reported too, with a warning above [`warn_far_share`](../reference/config/georef.md#georef.coverage.warn_far_share). Those points are extrapolated. Warnings are issued once per registration and location in a run. When they appear, make sure that refinement is on; if the master frame itself does not show the approaches the videos cover, choose another one ([Your own data](own-data.md#master-frames)). A master → orthophoto homography read from a cache written before v1.8.0 carries no inliers, so its coverage of the tracks is not checked.

### Accuracy report

`geotrax accuracy` shows, per location, which parts of the road the master → orthophoto registration pins down well and which it extrapolates. It reads the cached registrations (`<location>_registration.json`), so it takes about a second or two per location and registers nothing again:

```bash
# Every location of a project with the default folder layout
geotrax accuracy path/to/ORTHOPHOTOS

# One location, with the other files in folders of their own
geotrax accuracy path/to/master_frames/A_registration.json -orf path/to/orthophotos -osf path/to/segmentations
```

<figure markdown="span">
  [![Accuracy report of the sample location: the orthophoto with the inliers as orange dots and the visible road colored by its distance to the nearest inlier, next to a table with the share of the road per distance class](../images/georeference/accuracy_report.webp)](../images/georeference/accuracy_report.webp)
  <figcaption>The report of the sample location U. Select the image for full size.</figcaption>
</figure>

The map shows the part of the orthophoto that the master frame covers, colored by the distance to the nearest inlier: strongly on the road (the area of the lane polygons, widened by [`road_margin_m`](../reference/config/georef.md#georef.refinement.road_margin_m)), and pale elsewhere, such as the middle of an intersection without lane polygons. The shares count the road only. Without a segmentation file, they count the whole visible frame.

Next to each distance class stands a typical offset. It is **not measured at your location**: it is the median offset found at the 20 Songdo locations on road features held out from the fit, for registrations fitted to half of the features, with and without the road features of whole parts of the frame:

| Distance to the nearest inlier | 0–5 m | 5–10 m | 10–25 m | 25–50 m | over 50 m |
|---|---|---|---|---|---|
| Median offset | 0.04 m | 0.06 m | 0.14 m | 0.30 m | 0.56 m |

The offset grew from class to class at every location, but its size varied: at 25–50 m, for example, the medians of the single locations ranged from 0.18 to 0.57 m, and the last class rests on few samples from three locations. The Songdo orthophotos have a resolution of 0.03 m per pixel; expect larger offsets with a coarser one. Read the numbers as an order of magnitude, and the map as a guide to where positions deserve less trust.

The reports go to `results/` next to the registrations (`--output-folder` changes it):

- `<location>_accuracy.png`: the map.
- `registration_accuracy.csv`: one row per location, with the inliers and the share of them on the road, their RMS residual in meters, `k1` and `k2`, the two shares of the [coverage check](#coverage-check), the share of the road per distance class, the largest distance, and which fit was used. The RMS residual tells how closely the inliers fit, not how large the error is away from them. The table holds the locations of the latest run only, so a run for a single location replaces the table of all of them; give it another `--output-folder` to keep both.

A location is warned about when more than [`warn_far_share`](../reference/config/georef.md#georef.coverage.warn_far_share) of its road is farther than [`max_distance_m`](../reference/config/georef.md#georef.coverage.max_distance_m) from any inlier. The remedies are those of the coverage check.

The report covers the master → orthophoto step, which all videos of a location share. Each video adds its own reference → master registration, whose coverage `geotrax georeference` logs. Registrations made with `--no-geo-refine` or `--no-master` are not cached with their inliers and cannot be reported on, and a registration whose orthophoto or master frame has been replaced since is refused until `geotrax georeference` renews it.

## Expected accuracy

### Against the orthophoto

The master → orthophoto registrations of the 20 Songdo locations were compared on road features held out from the fit: the features were split into two halves by 10 m ground tiles, each half was fitted, and the other half measured. *Paper* stands for the registrations published with the [Songdo Traffic](https://doi.org/10.5281/zenodo.13828383) dataset, which were made with the method of the [geo-trax paper](https://doi.org/10.1016/j.trc.2025.105205). They were fitted without the split, to features from both halves, which if anything favours them. Errors are medians in meters, over the whole frame and over its outer quarter (the features farthest from the frame center).

| Whole frame / outer quarter | Paper | v1.8.0 | v1.9.0 | Radial term (`k1`) |
|---|---|---|---|---|
| **Mean of the 20 locations** | 0.17 / 0.34 | 0.11 / 0.20 | 0.10 / 0.14 | |
| A (strong lens distortion) | 0.42 / 0.50 | 0.14 / 0.18 | 0.09 / 0.09 | −0.028 |
| E (lens distortion) | 0.14 / 0.50 | 0.15 / 0.50 | 0.12 / 0.14 | −0.024 |
| J | 0.10 / 0.19 | 0.09 / 0.10 | 0.09 / 0.11 | −0.003 |
| S | 0.10 / 0.16 | 0.08 / 0.11 | 0.09 / 0.11 | −0.005 |

The gain is largest towards the frame edges, and at locations where the lens distorts or where the original inliers covered only part of the frame. The outer quarter was off by more than 0.3 m at eight locations with the method of the paper, at three with v1.8.0, and at two with v1.9.0. Compared with the paper, v1.9.0 lowers its error by more than 5 mm at 17 locations and raises it at one (C, by 2 cm); compared with v1.8.0, it lowers it at 14 and raises it at four, by at most 4 cm.

There is no ground truth for every position in a frame, so these numbers measure how closely road features in the drone image land on the same features in the orthophoto. They show how well a registration fits, and allow methods to be compared, but they leave out the position error of the orthophoto itself, which carries over into every trajectory. They are measured on the road because that is where the vehicles are; roofs and trees agree less well with a fit to the road than with a fit to everything.

### Against a probe vehicle

The [paper](https://doi.org/10.1016/j.trc.2025.105205) also compared the extracted trajectories with an independent source: a probe vehicle with an RTK-GNSS receiver, seen in fifteen passes over nine intersections. The measure is the perpendicular distance between the two trajectories (Table 6 of the paper). The comparison was repeated on the same detections, tracks and stabilization, with only the registrations replaced. Mean ± standard deviation in meters:

| Location | Paper | v1.8.0 | v1.9.0 |
|---|---|---|---|
| **E** | 0.459 ± 0.334 | 0.424 ± 0.290 | **0.293 ± 0.085** |
| G | 0.241 ± 0.073 | 0.190 ± 0.042 | 0.204 ± 0.040 |
| J | 0.494 ± 0.252 | 0.465 ± 0.245 | 0.461 ± 0.243 |
| K | 0.326 ± 0.220 | 0.319 ± 0.213 | 0.327 ± 0.217 |
| L | 1.879 ± 0.330 | 1.864 ± 0.336 | 1.870 ± 0.334 |
| M | 0.558 ± 0.616 | 0.549 ± 0.611 | 0.533 ± 0.615 |
| O | 0.647 ± 0.138 | 0.636 ± 0.121 | 0.609 ± 0.139 |
| P | 1.134 ± 1.200 | 1.133 ± 1.223 | 1.118 ± 1.248 |
| Q | 0.382 ± 0.259 | 0.361 ± 0.242 | 0.374 ± 0.256 |

At E, the only one of the nine with noticeable lens distortion, the mean deviation falls by about a third, its spread by three quarters, and the largest deviation from 1.20 to 0.44 m. At the other eight, the mean changes by less than 4 cm: the registration was not what limited the agreement there. The paper considers GNSS reflections and obstruction by tall buildings the likelier cause of the large values at L and P, and names others that no registration removes, such as the position of the receiver relative to the center of the bounding box. As in the paper, these are differences between two measurements rather than errors, and they come from one vehicle on one morning.

### Cost and remaining errors

At the three locations with the narrowest MAGSAC++ consensus, refinement raised the inliers from 39 to 882 (G), 373 to 2,403 (H) and 402 to 3,479 (Q), spanning 62–73% of the master frame. Registering a master frame against a 64-megapixel orthophoto takes about two to four minutes on a laptop CPU, nearly all of it feature detection, which refinement does not repeat; the refinement adds about 10 seconds, about half of it for the fit to the road, and runs once per location, since the result is cached. The reference → master step is repeated for every video, and the refinement adds about 10 seconds there too.

These are registration errors on the ground plane. Vehicle positions add the stabilization error and the parallax of the vehicle's own height: a box is drawn around the vehicle's top, which the drone sees displaced away from the point below it, by more for taller vehicles and for vehicles farther from that point.

## Compatibility with earlier versions

Positions change relative to earlier versions, by up to about a meter near the frame edges where a location was affected. v1.9.0 moves them again where the location has a segmentation file: on the roads of 18 of the 20 Songdo master frames by a median of 1 to 20 cm, and near the frame edges by up to 0.9 m, or 2.4 m at location E, where the earlier fit was furthest off; at the other two (G and S) the whole-frame fit is kept. `road_only: false` keeps all features in the fit. A registration cached by v1.8.0 is recomputed once on the first run with v1.9.0, and again whenever the location's segmentation file changes. The version used for the geo-trax paper and the Songdo Traffic dataset is pinned, so published results stay reproducible with it. `--no-geo-refine` (or `refinement.enabled: false`) reproduces the method of v1.7.0 and reads and writes the same `<location>.txt` cache.
