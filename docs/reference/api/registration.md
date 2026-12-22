# `geotrax.utils.registration`

Homography estimation between two images through a [Stabilo](https://rfonod.github.io/stabilo/) `Stabilizer`: the single implementation behind georeferencing (frame to master frame, master frame to orthophoto) and the analysis tools. Feature detection, matching and the robust fit are delegated to Stabilo, so every detector it supports is available here; the [Feature detectors](../../guides/feature-detectors.md) guide compares them.

## Registration

::: geotrax.utils.registration.estimate_homography

::: geotrax.utils.registration.estimate_registration

::: geotrax.utils.registration.Registration

## Refinement and lens distortion

`estimate_registration` refines stabilo's MAGSAC++ estimate over the whole frame and can estimate the source camera's radial distortion; the [Georeference](../../guides/georeference.md#registration-accuracy) guide explains when and why.

::: geotrax.utils.registration.PlanarModel

::: geotrax.utils.registration.undistort_points

::: geotrax.utils.registration.project

::: geotrax.utils.registration.guided_matches

::: geotrax.utils.registration.fit_planar_model

::: geotrax.utils.registration.inlier_coverage

::: geotrax.utils.registration.DISTORTION_MODES

::: geotrax.utils.registration.MAX_RADIAL_SHIFT

::: geotrax.utils.registration.GUIDED_CANDIDATES

::: geotrax.utils.registration.GUIDED_CHUNK

::: geotrax.utils.registration.DEFAULT_SEARCH_RADII_PCT

::: geotrax.utils.registration.REFITS_PER_RADIUS

::: geotrax.utils.registration.MIN_ROAD_INLIERS

::: geotrax.utils.registration.MIN_ROAD_HULL_SHARE

::: geotrax.utils.registration.ROAD_REACH

::: geotrax.utils.registration.MAX_BARE_ROAD_SHARE

::: geotrax.utils.registration.ROAD_SAMPLES

::: geotrax.utils.registration.MAX_ROAD_REFITS

::: geotrax.utils.registration.SCORE_GRID

::: geotrax.utils.registration.SCORE_CELL_MATCHES

## Settings

::: geotrax.utils.registration.DEFAULT_STABILIZER_KWARGS

::: geotrax.utils.registration.FIXED_STABILIZER_KWARGS

::: geotrax.utils.registration.KNOWN_STABILIZER_KWARGS

::: geotrax.utils.registration.MIN_MAX_FEATURES

::: geotrax.utils.registration.DL_MAX_FEATURES_CAP

## Detectors and devices

::: geotrax.utils.registration.DETECTOR_CHOICES

::: geotrax.utils.registration.DL_DETECTORS

::: geotrax.utils.registration.DEVICE_CHOICES
