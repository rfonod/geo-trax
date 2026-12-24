# How it works

Geo-trax turns a drone video into a table with one row per vehicle per frame: where the vehicle is on the map, how fast it moves, how large it is, and which lane it is in. This page shows how a video gets there, which files each stage reads and writes, and what the terms used throughout the guides mean.

<figure markdown="span">
  [![Three pictures of the same intersection: a drone video frame, the same frame with a rotated box, ID and speed on every vehicle, and the vehicle trajectories drawn on a north-up orthophoto, colored by vehicle class](../images/overview.webp)](../images/overview.webp)
  <figcaption>The sample clip on its way through the pipeline. Select the image for full size.</figcaption>
</figure>

## The stages

```mermaid
flowchart LR
  video([Drone video]) --> extract[extract]
  extract --> tracks([Tracks in pixels])
  tracks --> georef[georeference]
  assets([Orthophoto, master frame,<br>lane polygons, flight log]) --> georef
  georef --> csv([Trajectories on the map])
  csv --> aggregate[aggregate]
  csv --> export[export]
  tracks --> visualize[visualize]
  csv -. speed, lane .-> visualize
  tracks --> plot[plot]
  csv --> plot
```

Rectangles are commands, rounded boxes are files. [`geotrax batch`](batch.md) runs `extract`, `georeference`, `visualize` and `plot` in one go; `aggregate` and `export` are run afterwards.

| Stage | What it does | Needs | Writes |
|---|---|---|---|
| [extract](extract.md) | Detects vehicles, links them into tracks, and removes the drone's motion | the video | tracks (`.txt`), one transform per frame (`_vid_transf.txt`), run metadata (`.yaml`) |
| [georeference](georeference.md) | Places the tracks on the map; adds speed, acceleration, size in meters and lane | the tracks, an [orthophoto](own-data.md#orthophotos), and a master frame unless `--no-master`; optionally lane polygons and a flight log | trajectories (`.csv`), one transform per video (`_geo_transf.txt`) |
| [visualize](visualize.md) | Draws boxes, IDs, trails, speeds and lanes onto the video | the video and the tracks; the CSV for speeds and lanes | annotated videos (`_mode_X.mp4`) |
| [plot](plot.md) | Draws trajectory maps and distributions | the tracks or the CSV | PDF files in `plots/` |
| [aggregate](aggregate.md) | Merges the CSVs of many drones and flights into one dataset | CSVs with timestamps | a dataset folder (`DATASET/`) |
| [export](export.md) | Converts CSVs into GIS layers | CSVs | GeoPackage (`.gpkg`) or GeoJSON (`.geojson`) |

The files of a video carry its name, for example `A1.txt` and `A1.csv` for `A1.mp4`, and go to `results/` next to it by default.

Without an orthophoto, the pipeline still gives tracks, annotated videos and plots in pixel coordinates (`geotrax batch video.mp4 --no-geo`).

## One vehicle, step by step

A vehicle's position passes through several coordinate systems, and each step leaves its result in a file. These are the values of one bus (vehicle 65) in frame 75 of the [sample results](https://github.com/rfonod/geo-trax/tree/main/data/results-full):

| Step | Coordinates | Value | Column |
|---|---|---|---|
| 1. The detector finds the bus in the video frame | pixels of this frame | 2197.5, 1283.0 | `x_c`, `y_c` (unstabilized) in the `.txt` |
| 2. The frame is aligned with the reference frame, which removes the drone's motion | pixels of the reference frame | 2198.6, 1284.9 | `x_c`, `y_c` (stabilized) in the `.txt` |
| 3. The reference frame is registered to the orthophoto | pixels of the orthophoto | 5517.3, 2844.7 | `Ortho_X`, `Ortho_Y` in the `.csv` |
| 4. The orthophoto's georeferencing gives the position on Earth | WGS84 degrees | 37.3889338, 126.6631162 | `Latitude`, `Longitude` |
| 5. The position is projected into a local, metric system | meters in `target_crs` | 170166.79, 532230.59 | `Local_X`, `Local_Y` |

Steps 2 and 3 are matrix multiplications with the homographies in the two transform files; where geo-trax found [lens distortion](accuracy.md#lens-distortion), it is removed before step 3. The rest of the row follows from the metric positions and the lane polygons: the bus drives at 29.2 km/h, is 11.52 m long and 2.96 m wide, and is in lane 5 of road section `1_2`.

## Terms

Homography
:   A 3 × 3 matrix that maps the pixels of one picture of a flat scene onto another picture of it. Geo-trax uses one for each step from video frame to orthophoto.

Reference frame
:   The first processed frame of a video. Every other frame is aligned with it, so the tracks look as if the drone had stood still.

Orthophoto
:   A north-up aerial image without perspective, whose pixels have known coordinates. One per location.

Master frame
:   One drone frame per location that all videos of the location are registered through, so that the difficult registration to the orthophoto is done only once and is the same for all of them ([more](georeference.md#master-frames)).

Location ID
:   The letters a video's filename starts with (`A1.mp4` belongs to location `A`). It links the video to its orthophoto, master frame and lane polygons ([more](own-data.md#location-ids)).

Registration, inliers
:   Registering two images means finding the homography between them from points that match in both. The matches that agree with the result are its inliers; far from any inlier, the result is extrapolated ([more](accuracy.md)).

GSD
:   Ground sample distance: how many meters of ground one pixel covers. It depends on the camera and the flying height.
