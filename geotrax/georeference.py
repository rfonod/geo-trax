#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Robert Fonod (robert.fonod@ieee.org) and Haechan Cho (gkqkemwh@kaist.ac.kr)

"""
georeference.py - Georeferences the extracted vehicle tracking data using orthophotos.

This script is a crucial component of the Geo-trax pipeline that georeferences vehicle tracking data from stabilized drone footage
using orthophotos. It converts vehicle trajectories from video frame coordinates to geospatial coordinates (WGS84 or local CRS).
Key features include:
- Optional master frame approach for robust homography estimation
- Refinement of every registration by guided matching over the whole frame, with optional estimation of the
  drone camera's radial lens distortion (cfg -> georef -> refinement / distortion; --geo-refine, --geo-distortion),
  fitted to the features on the road where the location has a segmentation file (refinement -> road_only)
- Coverage check of every registration: where its inliers lie, and how far the tracks are from them
- Optional CUDA acceleration of the image registration (ORB detector; --geo-gpu)
- Road section and lane assignment using segmentation data
- Speed and acceleration estimation
- Vehicle dimension conversion to real-world units
- Bounding box visibility tracking
The script is designed for quasi-stationary drone operations like intersection monitoring.

Usage:
    geotrax georeference <source> [options]

Arguments:
    source                         : Path to the input video file.

Options:
    --help, -h                     : Show this help message and exit.
    --cfg, -c <path>               : Path to a custom pipeline config file. Defaults to the bundled config;
                                     run 'geotrax config show' to view it or 'geotrax config copy' to customize.
    --set, -st <KEY=VALUE>         : Override a pipeline config value for this run; repeat for more than
                                     one, e.g. --set matching.downsample_ratio=0.25. KEY is a dotted path
                                     or any unambiguous tail of one; VALUE uses YAML rules. Prefer the
                                     dedicated flag where one exists; passing both for the same key is an error.
    --output-folder, -of <str>     : Root folder for outputs (bare name or absolute path).
                                     Defaults to cfg -> output -> folder (historical default: 'results').
    --log-path, -lp <str>          : Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.
    --verbose, -v                  : Also show INFO messages on the console (default: warnings and key notices only).

Georeferencing Options:
    --ortho-folder, -orf <path>    : Custom path to the folder with orthophotos (.png, .tif, .txt).
                                     Defaults to cfg -> input -> ortho_folder, then 'ORTHOPHOTOS' at the
                                     same level as 'PROCESSED' in 'input'.
    --geo-source, -gs <str>        : Source of georeferencing parameters (metadata-tif, text-file, center-text-file).
                                     If not provided, the system will auto-detect. Defaults to cfg -> georef -> processing -> geo_source.
    --ref-frame, -rf <int>         : Use custom reference frame number. Must be the same as the one used for
                                     stabilization (cfg -> processing -> cut_frame_left); when this flag is not
                                     given, that value is adopted automatically and a mismatch is warned about.
                                     Defaults to cfg -> georef -> processing -> ref_frame.
    --no-master, -nm               : Disable the master frame approach regardless of config.
                                     When not set, cfg -> georef -> processing -> use_master applies.
    --master-folder, -mf <path>    : Custom path to the folder containing master frame files (.png).
                                     Defaults to cfg -> input -> master_folder, then '<ortho-folder>/master_frames'.
    --recompute, -r                : Force recompute master->ortho homography even if cached.
                                     Defaults to cfg -> georef -> processing -> recompute.
    --segmentation-folder, -osf <path> : Custom path to the folder containing orthophoto segmentation files (.csv).
                                         Defaults to cfg -> input -> segmentation_folder, then '<ortho-folder>/segmentations'.
    --geo-gpu / --no-geo-gpu, -gg  : CUDA-accelerate image registration (requires cfg -> georef -> matching ->
                                     detector_name: orb AND a CUDA-enabled OpenCV build; no CPU fallback).
                                     Defaults to cfg -> georef -> matching -> gpu.
    --geo-gpu-device-id, -ggid <int> : CUDA device index used when georeferencing GPU is enabled.
                                     Defaults to cfg -> georef -> matching -> gpu_device_id.
    --geo-detector, -gdet <str>    : Registration detector: classical (orb, sift, rsift, brisk, kaze, akaze)
                                     or learning-based (xfeat, disk, dedode, keynet, loftr).
                                     Defaults to cfg -> georef -> matching -> detector_name.
    --geo-device, -gdev <str>      : Torch device for the learning-based detectors/matchers (auto, cpu, cuda,
                                     mps); ignored by the classical detectors.
                                     Defaults to cfg -> georef -> matching -> device.
    --geo-refine / --no-geo-refine : Refine each registration by guided matching over the whole frame.
                                     Defaults to cfg -> georef -> refinement -> enabled.
    --geo-distortion <choice>      : Lens distortion of the drone camera in the refined registration: none,
                                     estimate, or auto. Defaults to cfg -> georef -> distortion -> mode.

Examples:

  1. Georeference tracking data using default settings and custom orthophoto folder:
     geotrax georeference path/to/video.mp4 -orf path/to/orthophotos

  2. Use a custom master frames folder and always recompute master->ortho homography:
     geotrax georeference path/to/video.mp4 -mf path/to/master -r

  3. Provide a custom segmentation folder and use a text file as the georeferencing source:
     geotrax georeference path/to/video.mp4 -osf path/to/segmentations -gs text-file

  4. Specify georeferencing source to be a .tif metadata file and disable the master frame approach:
     geotrax georeference path/to/video.mp4 -gs metadata-tif -nm

Notes:
  - Orthophotos must be georeferenced; their coordinate system must match
    cfg -> georef -> transformation -> source_crs (default: EPSG:4326 / WGS84).
  - Local coordinates, speeds, accelerations and dimensions are computed in
    cfg -> georef -> transformation -> target_crs, which must be projected and in metres. The
    default, EPSG:5186, suits South Korea only; a warning names the site's UTM zone when the CRS
    distorts distances there by more than 1%.
  - Additional options (image matching, CRS, kinematic filtering, etc.) live under cfg -> georef
    in the pipeline config; apart from the --geo-* flags above, those settings have no flag of
    their own and are changed there or with --set.
  - The master frame approach registers reference->master and master->ortho separately, improving homography
    robustness by leveraging a stable high-quality reference image. Use --no-master only when master frames
    are unavailable.
  - Video decoding behavior may vary across different systems due to variations in FFmpeg backend versions used
    by OpenCV, potentially affecting frame extraction consistency and georeferencing results. For reproducible
    outputs across environments, ensure consistent OpenCV and FFmpeg versions.
"""

import argparse
import hashlib
import json
import logging
import shutil
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from PIL import Image, TiffImagePlugin
from pyproj import CRS, Proj, Transformer
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from pyproj.exceptions import CRSError
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from geotrax import __version__
from geotrax.utils.cli_utils import add_cfg_arg, add_common_args, finalize_cli_args
from geotrax.utils.config_utils import load_config_all
from geotrax.utils.file_utils import (
    atomic_output,
    build_result_path,
    check_if_results_exist,
    detect_delimiter,
    determine_location_id,
    find_flight_log,
    get_ortho_folder,
    get_output_dir,
    no_vehicles_detected,
    read_recorded_stab_anchor,
    result_is_flight_log,
)
from geotrax.utils.logging_utils import setup_logger
from geotrax.utils.registration import (
    DETECTOR_CHOICES,
    DEVICE_CHOICES,
    DISTORTION_MODES,
    PlanarModel,
    Registration,
    estimate_registration,
    inlier_coverage,
    project,
)

# Execution-placement keys of cfg -> georef -> matching, at their shipped values (see compute_matching_hash).
MATCHING_PLACEMENT_DEFAULTS = {'gpu': False, 'gpu_device_id': 0, 'device': 'auto'}

# Largest distance distortion of target_crs at the site, as a fraction, accepted without a warning (see check_crs).
CRS_SCALE_TOLERANCE = 0.01

# (crs, location ID) pairs already warned about in this process, so a batch warns once per location.
_crs_warnings_issued = set()

# File name suffix of the refined master -> orthophoto cache, next to the legacy '<location>.txt'.
REGISTRATION_CACHE_SUFFIX = '_registration.json'

# Format version of the refined cache; a file with another version is recomputed.
REGISTRATION_CACHE_VERSION = 1

# Inlier pairs kept in the refined cache for the coverage check of each video.
MAX_CACHED_INLIERS = 5000

# What the results lack without a flight log.
NO_TIMESTAMPS_NOTE = "The results will have no 'Timestamp' column, and 'geotrax aggregate' will skip them."

# Smoothing filters for the speed, as accepted by apply_filter.
SPEED_FILTERS = ('gaussian', 'savgol')

# Coverage warnings already issued in this process, so a batch warns once per registration and location.
_coverage_warnings_issued = set()

def georeference(args: argparse.Namespace, logger: logging.Logger) -> None:
    """
    Georeference the tracking data using orthophotos.

    A video in which extraction detected no vehicles has no tracks file; it is reported and left
    without a CSV rather than treated as an error (see file_utils.no_vehicles_detected).
    """
    # load_config_all() has already reconciled the CLI flags with the config in both directions
    # (see sync_args_with_config), so args and config agree and either can be read from here on.
    full_config = load_config_all(args, logger, needs_model=False)
    config = full_config['georef']
    out_cfg = full_config['main'].get('output', {})
    if no_vehicles_detected(args.source, out_cfg):
        logger.warning(f"No vehicles were detected in '{args.source}', so there is nothing to georeference.")
        return
    protect_other_files(args.source, out_cfg, logger)
    validate_refinement_config(config, logger)
    validate_filtering_config(config, logger)

    n_steps = 8 if args.no_master else 10
    _bar_w = max(10, shutil.get_terminal_size().columns - 88)
    pbar = tqdm(total=n_steps, unit='step', colour='cyan', leave=True,
                desc=f'{args.source.name} - georeferencing      ',
                bar_format=f'{{l_bar}}{{bar:{_bar_w}}}{{r_bar}}')

    pbar.set_postfix_str('loading tracking data')
    location_id = determine_location_id(args.source, logger)
    track_id, frame_num, bbox_unstab, x_stab_frame, y_stab_frame, class_id, veh_dim_px, is_interpolated = get_tracking_data(args.source, logger, out_cfg)
    timestamps = get_timestamps(args.source, frame_num, logger)
    pbar.update()

    pbar.set_postfix_str('reading reference frame')
    resolve_reference_frame(args, full_config, config, logger)
    reference_frame, frame_size, fps = get_video_data(args.source, args.ref_frame, logger)
    pbar.update()

    pbar.set_postfix_str('loading orthophoto data')
    ortho_folder = get_ortho_folder(args.source, args.ortho_folder, logger)
    geo_source = get_geo_params_source(args.geo_source, ortho_folder, location_id, logger)
    ortho_params = get_ortho_parameters(ortho_folder, location_id, geo_source, config['transformation']['cutout_width_px'], logger)
    ortho_segmentation = get_road_section_lane_geometry(ortho_folder, args.segmentation_folder, location_id, logger)
    check_lane_numbers(ortho_segmentation, location_id, logger)
    pbar.update()

    road = get_road_region(ortho_segmentation, config, ortho_params, location_id, logger)
    if args.no_master:
        pbar.set_postfix_str('computing reference → orthophoto registration')
        ortho = get_orthophoto(ortho_folder, location_id, logger)
        registration_reference_to_ortho = compute_registration(
            reference_frame, ortho, ('reference', 'ortho'), location_id, config, logger,
            on_road=road.contains if road else None)
        model_reference_to_ortho = registration_reference_to_ortho.model
        inliers_ortho = {'reference -> ortho': registration_reference_to_ortho.dst_inliers}
        pbar.update()
    else:
        pbar.set_postfix_str('loading master frame')
        master_frame = get_master_frame(ortho_folder, args.master_folder, location_id, logger)
        pbar.update()

        pbar.set_postfix_str('computing master → orthophoto registration')
        model_master_to_ortho, master_inliers_ortho = get_master_to_ortho_registration(
            master_frame, ortho_folder, args.master_folder, location_id, args.recompute, config, logger, road)
        pbar.update()

        pbar.set_postfix_str('computing reference → master registration')
        on_road = (lambda points: road.contains(project(model_master_to_ortho.homography, points))) if road else None
        registration_reference_to_master = compute_registration(
            reference_frame, master_frame, ('reference', 'master'), location_id, config, logger,
            dst_model=model_master_to_ortho, on_road=on_road)
        model_reference_to_ortho = registration_reference_to_master.model.then(model_master_to_ortho.homography)
        inliers_ortho = {'master -> ortho': master_inliers_ortho,
                         'reference -> master': model_reference_to_ortho.apply(registration_reference_to_master.src_inliers)}
        pbar.update()

    pbar.set_postfix_str('transforming coordinates')
    x_stab_ortho, y_stab_ortho = model_reference_to_ortho.apply(np.column_stack((x_stab_frame, y_stab_frame))).T
    latitude, longitude = ortho2geo(x_stab_ortho, y_stab_ortho, ortho_params)
    source_crs = config['transformation']['source_crs']
    target_crs = config['transformation']['target_crs']
    check_crs(latitude, longitude, source_crs, target_crs, location_id, logger)
    x_local, y_local = geo2local(latitude, longitude, source_crs, target_crs)
    report_track_coverage(x_local, y_local, inliers_ortho, ortho_params, source_crs, target_crs, location_id, config.get('coverage', {}), logger)
    veh_dim_real = convert_dimensions(track_id, veh_dim_px, frame_size, model_reference_to_ortho, ortho_params, source_crs, target_crs)
    visibility = calculate_visibility(track_id, bbox_unstab, frame_size, config['filtering']['visibility_margin'])
    pbar.update()

    pbar.set_postfix_str('computing kinematics')
    veh_speed, veh_acceleration = compute_kinematics(track_id, frame_num, x_local, y_local, visibility, fps,
                                                     config['filtering']['filter_type'], config['filtering']['kernel_size'],
                                                     is_interpolated=is_interpolated)
    pbar.update()

    pbar.set_postfix_str('assigning road sections')
    road_section, lane_number = assign_road_section_lane(x_stab_ortho, y_stab_ortho, ortho_segmentation)
    check_lane_numbers(ortho_segmentation, location_id, logger, assigned=lane_number)
    pbar.update()

    pbar.set_postfix_str('saving results')
    georeferenced_df = create_and_format_georeferenced_df(track_id, timestamps, frame_num, x_stab_ortho, y_stab_ortho, x_local, y_local,
                                                      latitude, longitude, veh_dim_real, class_id, veh_speed, veh_acceleration,
                                                      road_section, lane_number, visibility, config['filtering']['min_traj_length'],
                                                      is_interpolated, logger=logger)
    save_homography(args.source, model_reference_to_ortho, logger, out_cfg)
    save_georeferenced_data(args.source, georeferenced_df, logger, out_cfg)
    pbar.update()

    pbar.set_postfix_str('done')
    pbar.close()


def get_tracking_data(source: Path, logger: logging.Logger, output_cfg: dict = None) -> tuple:
    """
    Load tracking data from the provided file.
    """
    tracking_data_exists, tracking_data_filepath = check_if_results_exist(source, 'processed', output_cfg=output_cfg)
    if not tracking_data_exists:
        logger.critical(f"No tracking data found for: '{source}'. Run the extraction stage ('geotrax extract') first.")
        sys.exit(1)
    delimiter = detect_delimiter(tracking_data_filepath)
    try:
        tracks = np.loadtxt(tracking_data_filepath, delimiter=delimiter, dtype=np.float64, ndmin=2)
    except Exception as e:
        logger.critical(f"Failed to load tracking data from: '{tracking_data_filepath}' due to: {e}")
        sys.exit(1)

    if tracks.size == 0:
        logger.critical(f"No valid tracking data found in: '{tracking_data_filepath}'.")
        sys.exit(1)
    elif tracks.shape[1] < 14:
        logger.critical(f"Invalid tracking data format in: '{tracking_data_filepath}'. Expected at least 14 columns: \
                [frame_id, vehicle_id, x_c_unstab, y_c_unstab, w_unstab, h_unstab, x_c_stab, y_c_stab, \
                    w_stab, h_stab, class_id, confidence, vehicle_length, vehicle_width]. Make sure you run \
                    geo-trax with stabilization enabled.")
        sys.exit(1)

    is_interpolated = tracks[:, 14].astype(int) if tracks.shape[1] >= 15 else None  # < 14 guard above ensures only 14- or 15-col files reach here

    return (tracks[:, 1].astype('int'),      # track_id
            tracks[:, 0].astype('int'),      # frame_num
            tracks[:, 2:6],                  # bbox_unstab
            tracks[:, 6],                    # x_stab
            tracks[:, 7],                    # y_stab
            tracks[:, 10].astype('int'),     # class_id
            tracks[:, 12:14],                # dimensions
            is_interpolated)                 # is_interpolated (None if not present)


def protect_other_files(source: Path, output_cfg: dict | None, logger: logging.Logger) -> None:
    """
    Exit 1 when the georeferenced results would overwrite the flight log of the video, its tracks or its
    stabilization transforms.
    """
    if result_is_flight_log(source, output_cfg):
        logger.critical(
            f"The georeferenced results of '{source}' would overwrite its flight log "
            f"'{build_result_path(source, 'georeferenced', output_cfg)}'. Choose another folder with --output-folder, or "
            "keep this one and set cfg -> output -> georeferenced_postfix (e.g. --set georeferenced_postfix=_geo)."
        )
        sys.exit(1)
    homography_filepath = build_result_path(source, 'geo_transformations', output_cfg)
    for result_type, key in (('processed', 'tracks_postfix'), ('video_transformations', 'stab_transform_postfix')):
        if build_result_path(source, result_type, output_cfg) == homography_filepath:
            logger.critical(
                f"The homography file '{homography_filepath}' would overwrite a result of the extraction: set different "
                f"values for cfg -> output -> geo_transform_postfix and {key}."
            )
            sys.exit(1)


def get_timestamps(source: Path, frame_num: np.ndarray, logger: logging.Logger) -> np.ndarray:
    """
    Get timestamps from the provided file (e.g. extracted from drone flight log).

    The log needs the columns 'frame' and 'timestamp'. A log without rows counts as none. Where it
    lists a frame more than once, the first entry is used; frames it lacks get an undefined timestamp.
    """
    timestamp_filepath = find_flight_log(source)
    if timestamp_filepath is not None:
        try:
            timestamps = pd.read_csv(timestamp_filepath)
        except pd.errors.EmptyDataError:
            timestamps = pd.DataFrame(columns=['frame', 'timestamp'])
        if not {'frame', 'timestamp'}.issubset(timestamps.columns):
            logger.critical(f"The flight log '{timestamp_filepath}' lacks a 'frame' or 'timestamp' column.")
            sys.exit(1)
        if timestamps.empty:
            logger.warning(f"The flight log '{timestamp_filepath}' has no rows. {NO_TIMESTAMPS_NOTE}")
            return np.array([])
        timestamps = timestamps.set_index('frame')
        if timestamps.index.has_duplicates:
            logger.warning(f"The flight log '{timestamp_filepath}' lists some frames more than once; using the first entry of each.")
            timestamps = timestamps[~timestamps.index.duplicated()]
        undefined_timestamp = "0000-00-00 00:00:00.000"
        if timestamps.index[0] != 0:
            logger.warning("The first frame number in the timestamps file is not 0. Adjusting the timestamps.")
            timestamps.index = timestamps.index - timestamps.index[0]
        results = timestamps['timestamp'].astype(object).reindex(frame_num).fillna(undefined_timestamp)
        logger.info(f"Loaded timestamps from: '{timestamp_filepath}'.")
        return np.array(results.tolist())
    else:
        logger.warning(f"No flight log found at '{source.with_suffix('.csv')}'. {NO_TIMESTAMPS_NOTE}")
        return np.array([])


def resolve_reference_frame(args: argparse.Namespace, full_config: dict, config: dict, logger: logging.Logger) -> None:
    """Keep the georeferencing anchor frame in step with the stabilization anchor frame.

    The ``x_c_stab``/``y_c_stab`` columns of the tracks file are expressed in the coordinate
    system of the frame ``extract.py`` handed to ``Stabilizer.set_ref_frame()``, which is
    ``cfg -> processing -> cut_frame_left``. Registering a *different* frame against the
    orthophoto silently displaces every trajectory by the drone drift between the two frames,
    so the two keys must agree (as stated in the config comment and the ``--ref-frame`` help).

    Nothing used to enforce that: both default to 0, so stock runs were correct, but passing
    ``--cut-frame-left N`` without also passing ``--ref-frame N`` produced a whole dataset that
    was wrong by a constant offset, with no warning. Adopt ``cut_frame_left`` when ``--ref-frame``
    was not explicitly given, and warn loudly when the user asked for two different frames.

    The stabilization anchor is the ``cut_frame_left`` recorded in the run-metadata YAML by the
    ``extract`` run that produced the tracks, not this run's value: a separate ``georeference`` (or
    ``batch --geo-only``, or a batch re-run that skips extraction) without ``--cut-frame-left`` would
    otherwise register frame 0 against coordinates stabilized to frame N. This run's value is used
    only when no readable metadata exists (results from before v1.4.0).
    """
    main_cfg = full_config.get('main', {})
    configured_anchor = main_cfg.get('processing', {}).get('cut_frame_left', 0)
    recorded_anchor = read_recorded_stab_anchor(args.source, main_cfg.get('output', {}))
    stab_ref_frame = configured_anchor if recorded_anchor is None else recorded_anchor
    if recorded_anchor is not None and configured_anchor is not None and recorded_anchor != configured_anchor:
        logger.warning(
            f"The tracks were stabilized against frame {recorded_anchor} (cut_frame_left recorded in the run "
            f"metadata), but this run uses cut_frame_left={configured_anchor}. Using frame {recorded_anchor} "
            f"as the stabilization reference frame."
        )
    if stab_ref_frame is None or args.ref_frame == stab_ref_frame:
        return

    if 'ref_frame' in getattr(args, '_cli_provided', frozenset()):
        logger.warning(
            f"Reference frame ({args.ref_frame}) differs from the stabilization reference frame "
            f"({stab_ref_frame}, cut_frame_left of the extraction run). The stabilized track coordinates "
            f"are expressed relative to frame {stab_ref_frame}, so every georeferenced coordinate will be "
            f"offset by the drone drift between the two frames. Pass '--ref-frame {stab_ref_frame}' "
            f"(or drop '--ref-frame') unless you know exactly why they should differ."
        )
        return

    logger.notice(
        f"Using reference frame {stab_ref_frame} to match the stabilization reference frame "
        f"(cut_frame_left of the extraction run; cfg -> georef -> processing -> ref_frame is {args.ref_frame})."
    )
    args.ref_frame = stab_ref_frame
    config.setdefault('processing', {})['ref_frame'] = stab_ref_frame


def get_video_data(video_filepath: Path, ref_frame_num: int, logger: logging.Logger) -> tuple:
    """
    Get video data (reference frame, frame dimensions, and FPS) from the video file.
    """
    cap = cv2.VideoCapture(str(video_filepath))
    if not cap.isOpened():
        logger.critical(f"Failed to open video file: '{video_filepath}'.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_frame_num)
    ret, ref_frame = cap.read()
    if not ret:
        logger.critical(f"Failed to read frame {ref_frame_num} from video file: '{video_filepath}'.")
        cap.release()
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        logger.critical(f"Failed to retrieve FPS from video file: '{video_filepath}'.")
        cap.release()
        sys.exit(1)

    frame_dimensions = ref_frame.shape[:2]
    cap.release()

    logger.info(f"Loaded reference frame {ref_frame_num} from: '{video_filepath}' with dimensions {frame_dimensions} and FPS {fps}.")
    return ref_frame, frame_dimensions, fps


def read_image(filepath: Path, description: str, logger: logging.Logger) -> np.ndarray:
    """
    Read an image as BGR, exiting 1 when it cannot be read.

    cv2.imread returns None for a corrupt or unsupported file instead of raising, and raises only for
    images beyond OpenCV's size limit.
    """
    try:
        image, reason = cv2.imread(str(filepath)), 'the file is not a readable image'
    except cv2.error as e:
        image, reason = None, e
    if image is None:
        logger.critical(f"Failed to load the {description} '{filepath}': {reason}.")
        sys.exit(1)
    return image


def get_orthophoto(ortho_folder: Path, location_id: str, logger: logging.Logger) -> np.ndarray:
    """
    Load the orthophoto image from the orthophoto folder.
    """
    ortho_filepath = ortho_folder / (location_id + '.png')
    if not ortho_filepath.exists():
        logger.critical(f"Orthophoto file '{ortho_filepath}' not found.")
        sys.exit(1)
    orthophoto = read_image(ortho_filepath, 'orthophoto', logger)
    logger.info(f"Loaded orthophoto from '{ortho_filepath}' with dimensions: {orthophoto.shape}.")
    return orthophoto


def get_ortho_parameters(ortho_folder: Path, location_id: str, geo_source: str, cutout_width_px: int | None, logger: logging.Logger) -> tuple:
    """
    Get orthophoto parameters from .tif metadata or .txt files.

    Exits 1 when a file that the source needs is missing or cannot be read, which happens when the
    source is given explicitly and so is not derived from the files present.
    """
    ortho_filepath = ortho_folder / (location_id + '.png')
    if geo_source == "metadata-tif":
        tif_filepath = ortho_filepath.with_suffix('.tif')
        try:
            with Image.open(tif_filepath) as img_tif:
                params = read_geotiff_parameters(img_tif) if isinstance(img_tif, TiffImagePlugin.TiffImageFile) else None
        except OSError as e:
            logger.critical(f"Failed to read the GeoTIFF '{tif_filepath}' due to: {e}")
            sys.exit(1)
        if params is None:
            logger.error(f"Failed to read georeferencing parameters from .tif metadata for orthophoto: '{ortho_filepath}'.")
            sys.exit(1)
        lng0, lat0, dlng, dlat, skew_x, skew_y = params
    elif geo_source == "text-file":
        ortho_params = read_ortho_parameter_values(ortho_filepath.with_suffix('.txt'), 4, logger)
        lng0, lat0, dlng, dlat = ortho_params[:4]
        skew_x, skew_y = ortho_params[4:6] if len(ortho_params) == 6 else (0.0, 0.0)
    elif geo_source == "center-text-file":
        center_filepath = ortho_filepath.with_name(f"{ortho_filepath.stem}_center.txt")
        center_offset_x, center_offset_y = read_ortho_parameter_values(center_filepath, 2, logger)[:2]
        if not ortho_filepath.exists():
            logger.critical(f"Orthophoto file '{ortho_filepath}' not found.")
            sys.exit(1)
        try:
            with Image.open(ortho_filepath) as img:
                ortho_width_px = img.size[0]
        except Exception as e:
            logger.critical(f"Failed to read orthophoto '{ortho_filepath}' due to: {e}")
            sys.exit(1)
        if cutout_width_px is None:
            width_half = ortho_width_px // 2
        else:
            width_half = cutout_width_px // 2

        ortho_params = read_ortho_parameter_values(ortho_filepath.with_name("ortho_parameters.txt"), 4, logger)
        lngs, lats, dlng, dlat = ortho_params[:4]
        skew_x, skew_y = ortho_params[4:6] if len(ortho_params) == 6 else (0.0, 0.0)

        lng0 = lngs + (center_offset_x - width_half) * dlng + (center_offset_y - width_half) * skew_x
        lat0 = lats + (center_offset_y - width_half) * dlat + (center_offset_x - width_half) * skew_y

        if cutout_width_px is not None and cutout_width_px != ortho_width_px:
            cutout_scale = cutout_width_px/ortho_width_px
            dlng, dlat, skew_x, skew_y = (param * cutout_scale for param in (dlng, dlat, skew_x, skew_y))
    else:
        logger.error(f"Invalid geo_source: '{geo_source}'.")
        sys.exit(1)
    logger.info(f"Loaded orthophoto parameters from a '{geo_source}' for orthophoto: '{ortho_filepath.name}'.")

    return lng0, lat0, dlng, dlat, skew_x, skew_y


def read_geotiff_parameters(img_tif: TiffImagePlugin.TiffImageFile) -> tuple | None:
    """
    Read (lng0, lat0, dlng, dlat, skew_x, skew_y) from a GeoTIFF's georeferencing tags.

    A GeoTIFF places the raster either with ModelTransformationTag (34264), a row-major 4x4
    matrix and the only form that can express skew, or with ModelTiepointTag (33922) plus
    ModelPixelScaleTag (33550). The spec makes the two mutually exclusive, so the transformation
    matrix is read on its own: reading the tiepoint and scale first raised KeyError on every
    compliant skewed file before its skew was ever reached. In the matrix, m[0]/m[5] are the
    pixel sizes (m[5] already negative for a north-up image), m[3]/m[7] the origin, and m[1]/m[4]
    the x-from-y and y-from-x skews; m[2] is the elevation coefficient, which reading as a skew
    dropped the latitude's dependence on ortho_x (see ortho2geo). The scale tag stores the y pixel
    size as a positive number, hence the sign flip. The tiepoint ties raster position (i, j), usually
    but not always (0, 0), to its coordinates, so the origin is moved back from there to the top-left
    corner. Returns None when neither form is present.
    """
    tags = img_tif.tag_v2
    if 34264 in tags:
        m = tags[34264]
        return m[3], m[7], m[0], m[5], m[1], m[4]
    if 33922 in tags and 33550 in tags:
        tiepoint, scale = tags[33922], tags[33550]
        lng0 = tiepoint[3] - tiepoint[0] * scale[0]
        lat0 = tiepoint[4] + tiepoint[1] * scale[1]
        return lng0, lat0, scale[0], -scale[1], 0.0, 0.0
    return None


def get_geo_params_source(geo_source: str | None, ortho_folder: Path, location_id: str, logger: logging.Logger) -> str:
    """
    Detects the source of georeferencing parameters (either in .tif metadata or .txt files).
    Determines if an orthophoto cutout approach is used based on the presence of *_center.txt and ortho_parameters.txt.
    With a .tif file as the source, detected or given, a missing .png file is created from it.
    """
    ortho_filepath = ortho_folder / (location_id + '.png')
    png_file = ortho_filepath.with_suffix('.png')
    tif_file = ortho_filepath.with_suffix('.tif')
    if geo_source is not None:
        if geo_source not in ['metadata-tif', 'text-file', 'center-text-file']:
            logger.critical(f"Invalid --geo-source argument: '{geo_source}'. Use 'metadata-tif', 'text-file', or 'center-text-file'.")
            sys.exit(1)
        if geo_source == 'metadata-tif' and tif_file.exists():
            create_png_from_tif(tif_file, png_file, logger)
        return geo_source

    txt_file = ortho_filepath.with_suffix('.txt')
    txt_center_file = ortho_filepath.with_name(f"{ortho_filepath.stem}_center.txt")
    txt_params_file = ortho_filepath.with_name("ortho_parameters.txt")

    if tif_file.exists() and (txt_file.exists() or (txt_center_file.exists() and txt_params_file.exists())):
        logger.error(f"Both .tif and .txt files are present for orthophoto '{ortho_filepath}'. Specify the source using the '--geo-source' argument.")
        sys.exit(1)

    if tif_file.exists():
        create_png_from_tif(tif_file, png_file, logger)
        return "metadata-tif"

    if txt_file.exists() and txt_center_file.exists() and txt_params_file.exists():
        logger.error(f"Both '.txt' and '_center.txt' files are present for orthophoto: '{ortho_filepath}'. Specify the source using the '--geo-source' argument.")
        sys.exit(1)
    if txt_file.exists():
        return "text-file"
    if txt_center_file.exists() and txt_params_file.exists():
        return "center-text-file"

    logger.error(f"No georeferencing parameters found for orthophoto: '{ortho_filepath}'. Specify the source using the '--geo-source' argument.")
    sys.exit(1)


def create_png_from_tif(tif_file: Path, png_file: Path, logger: logging.Logger) -> None:
    """
    Convert a .tif orthophoto to the .png file that the registration reads, unless that file exists.
    """
    if png_file.exists():
        return
    logger.warning(f"No '.png' file found for orthophoto '{png_file}'. Converting the .tif file to '.png'...")
    ortho = read_image(tif_file, 'orthophoto', logger)
    try:
        with atomic_output(png_file, keep_suffix=True, shared=True) as tmp_path:
            if not cv2.imwrite(str(tmp_path), ortho):
                raise OSError('the image could not be written')
    except (OSError, cv2.error) as e:
        logger.error(f"Failed to convert '{tif_file}' to '{png_file}' due to: {e}")
        sys.exit(1)
    logger.info(f"Converted '{tif_file}' to '{png_file}'.")


def read_ortho_parameter_values(filepath: Path, required: int, logger: logging.Logger) -> np.ndarray:
    """
    Load the numbers of an orthophoto parameter file, exiting when it does not hold the required ones.
    """
    try:
        values = np.atleast_1d(read_ortho_config_file(filepath))
    except (OSError, ValueError) as e:
        logger.critical(f"Failed to read the orthophoto parameters from '{filepath}' due to: {e}")
        sys.exit(1)
    if values.ndim != 1 or len(values) < required or not np.isfinite(values[:required]).all():
        logger.critical(f"The orthophoto parameter file '{filepath}' must hold at least {required} numbers.")
        sys.exit(1)
    return values


def read_ortho_config_file(filepath: Path) -> np.ndarray:
    """
    Load orthophoto parameters from a .txt file.
    """
    processed_lines = []
    with open(filepath) as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line and not stripped_line.startswith('#'):
                processed_lines.append(stripped_line)

    ortho_params = np.genfromtxt(processed_lines, delimiter=None)
    return ortho_params


def get_road_section_lane_geometry(ortho_folder: Path, segmentation_folder: Path | None, location_id: str, logger: logging.Logger) -> pd.DataFrame:
    """
    Load road section and lane number geometry from the orthophoto segmentation file.

    The section labels are read as text, exactly as written: a label such as '11' would otherwise
    become the number 11.0 next to points outside every lane, and one such as 'NA' an empty cell.
    """
    if segmentation_folder is None:
        segmentation_filepath = ortho_folder / 'segmentations' / (location_id + '.csv')
    else:
        segmentation_filepath = segmentation_folder / (location_id + '.csv')
    if segmentation_filepath.exists():
        logger.info(f"Loaded road section and lane number geometry from: '{segmentation_filepath}'.")
        ortho_segmentation = pd.read_csv(segmentation_filepath).iloc[:, :10]
        labels = pd.read_csv(segmentation_filepath, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0]
        ortho_segmentation.isetitem(0, labels.where(labels != '').to_numpy())
        return ortho_segmentation
    else:
        logger.warning(f"No segmentation file found for: '{segmentation_filepath}'. Road section and lane number will not be assigned.")
        return pd.DataFrame()


def check_lane_numbers(ortho_segmentation: pd.DataFrame, location_id: str, logger: logging.Logger,
                       assigned: np.ndarray | None = None) -> None:
    """
    Warn about lanes of the segmentation file that are not numbered, or exit when a vehicle is on one.

    Lane_Number holds integers, so such a label is harmless until a trajectory point lies on that lane.
    The file is therefore checked without ``assigned`` before any registration runs, which only warns,
    and the lanes ``assigned`` to the points are checked once they are known. An empty cell is allowed
    and leaves Lane_Number empty.
    """
    if ortho_segmentation.empty:
        return
    lanes = ortho_segmentation.iloc[:, 1] if assigned is None else pd.Series(assigned)
    invalid = lanes[lanes.notna() & ~np.isfinite(pd.to_numeric(lanes, errors='coerce'))]
    if invalid.empty:
        return
    message = (f"Lane numbers in the segmentation file of location '{location_id}' must be integers; "
               f"found {', '.join(repr(str(lane)) for lane in invalid.unique()[:5])}")
    if assigned is None:
        logger.warning(f"{message}. Georeferencing stops if a vehicle is on such a lane.")
        return
    logger.critical(f"{message} on a lane with vehicles.")
    sys.exit(1)


def create_polygon(row: pd.Series) -> Polygon:
    """
    Create a polygon from the row of a DataFrame.
    """
    return Polygon([(row['tlx'], row['tly']), (row['blx'], row['bly']), (row['brx'], row['bry']), (row['trx'], row['try'])])


@dataclass(frozen=True)
class RoadRegion:
    """The road area of a location in orthophoto pixels, and a digest of the polygons it was built from."""

    geometry: BaseGeometry
    digest: str

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Whether each orthophoto position, shape (N, 2), lies on the road."""
        return shapely.contains_xy(self.geometry, points[:, 0], points[:, 1])


def get_road_region(ortho_segmentation: pd.DataFrame, config: dict, ortho_params: tuple, location_id: str,
                    logger: logging.Logger) -> RoadRegion | None:
    """
    Build the area whose features the refined registrations are fitted to, from the lane polygons.

    Returns None, which fits all features, when refinement or road_only is off, or the location has
    no segmentation file; otherwise the area of build_road_region.
    """
    refinement = config.get('refinement') or {}
    if not refinement.get('enabled', False) or not refinement.get('road_only', False):
        return None
    if ortho_segmentation.empty:
        logger.info("Without a segmentation file, the registrations are fitted to all features rather than to those "
                    "on the road.")
        return None
    return build_road_region(ortho_segmentation, config, ortho_params, location_id, logger)


def build_road_region(ortho_segmentation: pd.DataFrame, config: dict, ortho_params: tuple, location_id: str,
                      logger: logging.Logger) -> RoadRegion:
    """
    Merge the lane polygons and widen them by cfg -> georef -> refinement -> road_margin_m.

    The margin is converted to orthophoto pixels in target_crs, so the CRS setup is checked here
    first, before any registration runs.
    """
    polygons = shapely.make_valid(ortho_segmentation.apply(create_polygon, axis=1).to_numpy())
    area = shapely.union_all(polygons)
    centre = np.array([area.centroid.x, area.centroid.y])
    probe = np.array([centre, centre + [1, 0], centre + [0, 1]])
    source_crs, target_crs = config['transformation']['source_crs'], config['transformation']['target_crs']
    check_crs(*ortho2geo(probe[:, 0], probe[:, 1], ortho_params), source_crs, target_crs, location_id, logger)
    local = np.column_stack(ortho2local(probe[:, 0], probe[:, 1], ortho_params, source_crs, target_crs))
    metres_per_px = np.sqrt(abs(np.linalg.det(local[1:] - local[0])))
    region = area.buffer(config['refinement']['road_margin_m'] / metres_per_px)
    shapely.prepare(region)
    digest = hashlib.sha256(ortho_segmentation.to_csv(index=False).encode()).hexdigest()
    return RoadRegion(region, digest)


def assign_road_section_lane(ortho_x: np.ndarray, ortho_y: np.ndarray, ortho_segmentation: pd.DataFrame) -> tuple:
    """
    Assign road section and lane number to the vehicle trajectory points based on orthophoto segmentation.

    A point inside several polygons takes both labels from the first of them in the file, empty or not.
    """
    if ortho_segmentation.empty:
        return np.full(len(ortho_x), np.nan), np.full(len(ortho_x), np.nan)

    ortho_segmentation['geometry'] = ortho_segmentation.apply(create_polygon, axis=1)

    ortho_segmentation_gdf = gpd.GeoDataFrame(ortho_segmentation, geometry='geometry')
    ortho_segmentation_gdf.columns = ['section', 'lane', 'tlx', 'tly', 'blx', 'bly', 'brx', 'bry', 'trx', 'try', 'geometry']

    geometry = gpd.points_from_xy(ortho_x, ortho_y)
    ortho_points_gdf = gpd.GeoDataFrame({'geometry': geometry})

    ortho_points_gdf = gpd.sjoin(ortho_points_gdf, ortho_segmentation_gdf[['section', 'lane', 'geometry']], how='left', predicate='within')
    ortho_points_gdf = ortho_points_gdf[~ortho_points_gdf.index.duplicated()]

    road_section = ortho_points_gdf['section'].to_numpy()
    lane_number = ortho_points_gdf['lane'].to_numpy()

    return road_section, lane_number


def get_master_frame(ortho_folder: Path, master_folder: Path | None, location_id: str, logger: logging.Logger) -> np.ndarray:
    """
    Get the master frame from the master frames folder.
    """
    if master_folder is None:
        master_filepath = ortho_folder / 'master_frames' / (location_id + '.png')
    else:
        master_filepath = master_folder / (location_id + '.png')
    if not master_filepath.exists():
        logger.error(f"Master frame file '{master_filepath}' not found. If you do not want to use a master frame, use the '--no-master' option.")
        sys.exit(1)
    master_frame = read_image(master_filepath, 'master frame', logger)
    logger.info(f"Loaded master frame from: '{master_filepath}' to act as an intermediate frame.")

    return master_frame


def validate_refinement_config(config: dict, logger: logging.Logger) -> None:
    """
    Stop with an error on an invalid cfg -> georef -> distortion -> mode or refinement -> road_margin_m.

    Checked before any registration runs, so a typo does not cost a full orthophoto registration first.
    """
    mode = (config.get('distortion') or {}).get('mode', 'none')
    if mode not in DISTORTION_MODES:
        logger.error(f"Invalid cfg -> georef -> distortion -> mode '{mode}'; choose one of {list(DISTORTION_MODES)}.")
        sys.exit(1)
    margin = (config.get('refinement') or {}).get('road_margin_m', 0.0)
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 <= margin < np.inf:
        logger.error(f"Invalid cfg -> georef -> refinement -> road_margin_m '{margin}'; it must be a distance in "
                     f"metres, 0 or more.")
        sys.exit(1)


def validate_filtering_config(config: dict, logger: logging.Logger) -> None:
    """
    Stop with an error on an invalid cfg -> georef -> filtering -> filter_type or kernel_size.

    Checked before any registration runs, like validate_refinement_config. The savgol filter fits a
    parabola, so its window needs at least 3 frames; an even kernel_size is raised by one.
    """
    filter_type, kernel_size = config['filtering']['filter_type'], config['filtering']['kernel_size']
    if filter_type not in SPEED_FILTERS:
        logger.error(f"Invalid cfg -> georef -> filtering -> filter_type '{filter_type}'; choose one of {list(SPEED_FILTERS)}.")
        sys.exit(1)
    valid = isinstance(kernel_size, (int, float)) and not isinstance(kernel_size, bool) and 0 < kernel_size < np.inf
    if filter_type == 'savgol':
        valid = valid and kernel_size >= 2 and float(kernel_size).is_integer()
    if not valid:
        needed = 'a whole number of frames, 2 or more' if filter_type == 'savgol' else 'a number of frames above 0'
        logger.error(f"Invalid cfg -> georef -> filtering -> kernel_size '{kernel_size}'; filter_type '{filter_type}' needs {needed}.")
        sys.exit(1)


def compute_registration(img_src: np.ndarray, img_dst: np.ndarray, src_dst: tuple, location_id: str, config: dict,
                         logger: logging.Logger, dst_model: PlanarModel | None = None,
                         on_road: Callable[[np.ndarray], np.ndarray] | None = None) -> Registration:
    """
    Register a source image onto a destination image and report the result.

    `config` is the whole `cfg -> georef` section: `matching` is forwarded to stabilo, and
    `refinement` and `distortion` control the refit (see registration.estimate_registration), which
    `on_road` limits to the features on the road. The stats line is logged as a warning below 50
    inliers, and the inliers' coverage of the source frame is checked against `coverage`
    (report_frame_coverage). Exits with status 1 when no homography is found.
    """
    registration = estimate_registration(img_src, img_dst, logger, config.get('refinement'), config.get('distortion'),
                                         dst_model, on_road, **config['matching'])
    if registration is None:
        sys.exit(1)

    stats_txt = registration.stats_text(src_dst)
    if registration.inliers < 50:
        logger.warning(stats_txt)
    else:
        logger.info(stats_txt)
    height, width = img_src.shape[:2]
    report_frame_coverage(registration.src_inliers, width, height, src_dst, location_id, config.get('coverage', {}), logger)
    return registration


def report_frame_coverage(points: np.ndarray, width: int, height: int, src_dst: tuple, location_id: str,
                          coverage_cfg: dict, logger: logging.Logger) -> dict:
    """
    Log how much of the source frame a registration's inliers cover, and warn when it is too little.

    Away from its inliers a homography is extrapolated, so positions there are less accurate. The
    thresholds are cfg -> georef -> coverage -> warn_hull_share and warn_cell_share; a warning is
    issued once per registration and location in a process. Returns the measures of inlier_coverage.
    """
    stats = inlier_coverage(points, width, height, coverage_cfg.get('grid', 6), coverage_cfg.get('min_points_per_cell', 3))
    name = f"{src_dst[0]} -> {src_dst[1]}"
    message = (f"Inliers of the '{name}' registration span {stats['hull_share']:.0%} of the {src_dst[0]} frame "
               f"(convex hull) and cover {stats['cell_share']:.0%} of its grid cells.")
    too_little = (stats['hull_share'] < coverage_cfg.get('warn_hull_share', 0.5)
                  or stats['cell_share'] < coverage_cfg.get('warn_cell_share', 0.5))
    key = (name, location_id)
    if too_little and key not in _coverage_warnings_issued:
        _coverage_warnings_issued.add(key)
        logger.warning(message + " Positions far from the inliers are extrapolated and less accurate; see "
                       "https://rfonod.github.io/geo-trax/guides/accuracy/#coverage-check")
    else:
        logger.info(message)
    return stats


def report_track_coverage(x_local: np.ndarray, y_local: np.ndarray, inliers_ortho: dict, ortho_params: tuple,
                          source_crs: str, target_crs: str, location_id: str, coverage_cfg: dict,
                          logger: logging.Logger) -> dict:
    """
    Log the share of track points far from the nearest inlier of each registration step.

    `inliers_ortho` maps a step name to its inlier positions in orthophoto pixels (None when the
    step was loaded from an unrefined '<location>.txt' cache, which holds none). The distance limit is
    cfg -> georef -> coverage -> max_distance_m; above warn_far_share a warning is issued, once per
    step and location in a process. Returns `{step: share}`.
    """
    max_distance = coverage_cfg.get('max_distance_m', 25.0)
    warn_share = coverage_cfg.get('warn_far_share', 0.1)
    tracks = np.column_stack((x_local, y_local))
    tracks = tracks[np.isfinite(tracks).all(axis=1)]
    shares = {}
    for step, points in inliers_ortho.items():
        if points is None or len(points) == 0 or len(tracks) == 0:
            logger.info(f"No inliers are available for the '{step}' registration (it was loaded from the unrefined cache "
                        f"'{location_id}.txt', which does not hold them), so its coverage of the tracks is not checked.")
            continue
        inlier_x, inlier_y = ortho2local(points[:, 0], points[:, 1], ortho_params, source_crs, target_crs)
        distance, _ = cKDTree(np.column_stack((inlier_x, inlier_y))).query(tracks)
        share = float((distance > max_distance).mean())
        shares[step] = share
        message = (f"{share:.1%} of the track points lie more than {max_distance:g} m from the nearest inlier of the "
                   f"'{step}' registration (median distance {np.median(distance):.1f} m).")
        key = ('tracks', step, location_id)
        if share > warn_share and key not in _coverage_warnings_issued:
            _coverage_warnings_issued.add(key)
            logger.warning(message + " The map is extrapolated there, so positions are less accurate.")
        else:
            logger.info(message)
    return shares


def get_master_to_ortho_registration(master_frame: np.ndarray, ortho_folder: Path, master_folder: Path | None,
                                     location_id: str, recompute: bool, config: dict, logger: logging.Logger,
                                     road: RoadRegion | None = None) -> tuple:
    """
    Get the master frame -> orthophoto model, from the per-location cache or by registration.

    Returns `(model, inliers_ortho)`: a PlanarModel (with the master camera's radial distortion
    when it was estimated) and the registration's inlier positions in orthophoto pixels, or None
    when they are not cached.

    With refinement disabled the legacy '<location_id>.txt' cache is used exactly as before
    (get_master_to_ortho_homography). With refinement enabled the result is cached in
    '<location_id>_registration.json' instead, so a legacy file, such as the one shipped with
    Songdo Traffic, is never overwritten by a refined result. That cache is recomputed when the
    segmentation behind `road`, the area the registration is fitted to, changes.
    """
    folder = ortho_folder / 'master_frames' if master_folder is None else master_folder
    if not (config.get('refinement') or {}).get('enabled', False):
        homography, inliers_ortho = get_master_to_ortho_homography(master_frame, ortho_folder, master_folder, location_id,
                                                                   recompute, config, logger)
        height, width = master_frame.shape[:2]
        return PlanarModel(homography, 0.0, 0.0, width, height), inliers_ortho

    cache_filepath = folder / f'{location_id}{REGISTRATION_CACHE_SUFFIX}'
    hashes = {
        'master': compute_hash(master_frame),
        'ortho': compute_file_hash(ortho_folder / (location_id + '.png')),
        'matching': compute_matching_hash(config['matching']),
        'refinement': compute_refinement_hash(config),
        'segmentation': road.digest if road else None,
    }
    if cache_filepath.exists() and not recompute:
        cached = read_registration_cache(cache_filepath, hashes, logger)
        if cached is not None:
            return cached

    registration = compute_registration(master_frame, get_orthophoto(ortho_folder, location_id, logger), ('master', 'ortho'),
                                        location_id, config, logger, on_road=road.contains if road else None)
    write_registration_cache(cache_filepath, registration, hashes, master_frame.shape, logger)
    return registration.model, registration.dst_inliers


def compute_refinement_hash(config: dict) -> str:
    """
    Hash of the cfg -> georef -> refinement and distortion blocks, stored in the refined cache.

    The coverage block is left out: it changes only what is reported, not the registration.
    """
    return compute_config_hash({'refinement': config.get('refinement'), 'distortion': config.get('distortion')})


def read_registration_cache(filepath: Path, hashes: dict, logger: logging.Logger) -> tuple | None:
    """
    Read a refined master -> orthophoto cache, or return None when it is stale or unreadable.

    Returns `(model, inliers_ortho)` like get_master_to_ortho_registration.
    """
    try:
        with open(filepath) as file:
            cached = json.load(file)
        if cached.get('format_version') != REGISTRATION_CACHE_VERSION:
            logger.warning(f"'{filepath}' has another format version; recomputing the 'master -> orthophoto' registration.")
            return None
        stale = [name for name, value in hashes.items() if cached['hashes'].get(name) != value]
        if stale:
            logger.warning(f"The {', '.join(stale)} input(s) of '{filepath}' changed; recomputing the "
                           f"'master -> orthophoto' registration.")
            return None
        width, height = cached['frame_size']
        model = PlanarModel(np.array(cached['homography'], dtype=np.float64), float(cached['k1']), float(cached['k2']),
                            int(width), int(height))
        inliers_ortho = np.array(cached['inliers_ortho'], dtype=np.float64).reshape(-1, 2)
    except Exception as e:
        logger.warning(f"Cannot read the cached 'master -> orthophoto' registration '{filepath}' ({e}); recomputing it.")
        return None
    logger.info(f"Loaded 'master -> orthophoto' registration from: '{filepath}'. {cached.get('stats', '')}")
    return model, inliers_ortho


def write_registration_cache(filepath: Path, registration: Registration, hashes: dict, frame_shape: tuple,
                             logger: logging.Logger) -> None:
    """
    Write a refined master -> orthophoto cache atomically.

    The JSON file holds the homography (on undistorted master pixels), the radial coefficients, the
    master frame size, the input hashes, the stats line and up to MAX_CACHED_INLIERS inlier pairs,
    so later videos can check their tracks' coverage without registering again.
    """
    keep = np.arange(len(registration.src_inliers))
    if len(keep) > MAX_CACHED_INLIERS:
        keep = np.sort(np.random.default_rng(0).choice(keep, MAX_CACHED_INLIERS, replace=False))
    height, width = frame_shape[:2]
    content = {
        'format_version': REGISTRATION_CACHE_VERSION,
        'geotrax_version': __version__,
        'homography': registration.model.homography.tolist(),
        'k1': registration.model.k1,
        'k2': registration.model.k2,
        'frame_size': [width, height],
        'hashes': hashes,
        'stats': registration.stats_text(('master', 'ortho')),
        'method': registration.method,
        'inliers': registration.inliers,
        'rms_px': registration.rms_px,
        'radial_note': registration.radial_note,
        'road_note': registration.road_note,
        'inliers_master': np.round(registration.src_inliers[keep], 2).tolist(),
        'inliers_ortho': np.round(registration.dst_inliers[keep], 2).tolist(),
    }
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(filepath, shared=True) as tmp_filepath, open(tmp_filepath, 'w') as file:
            json.dump(content, file, indent=1)
    except Exception as e:
        logger.error(f"Failed to save 'master -> orthophoto' registration to '{filepath}' due to: {e}")
        sys.exit(1)
    logger.info(f"Computed and saved 'master -> orthophoto' registration to: '{filepath}'.")


def get_master_to_ortho_homography(master_frame: np.ndarray, ortho_folder: Path, master_folder: Path | None, location_id: str, recompute: bool, config: dict, logger: logging.Logger) -> tuple:
    """
    Get the legacy (unrefined) homography between the master frame and the orthophoto.

    Used when cfg -> georef -> refinement -> enabled is false. `config` is the whole cfg -> georef
    section. Returns `(homography, inliers_ortho)`; the inliers are None when the homography comes
    from the cache, which does not store them.

    The result is cached per location in '<master folder>/<location_id>.txt', shared by every video
    of that location. An unreadable cache (empty or torn by an interrupted write) is recomputed
    rather than fatal, and the cache is written atomically so readers never see a partial file.
    """
    if master_folder is None:
        homography_filepath = ortho_folder / 'master_frames' / (location_id + '.txt')
    else:
        homography_filepath = master_folder / (location_id + '.txt')

    current_master_hash = compute_hash(master_frame)
    current_ortho_hash = compute_file_hash(ortho_folder / (location_id + '.png'))
    current_matching_hash = compute_matching_hash(config['matching'])

    if homography_filepath.exists() and not recompute:
        try:
            with open(homography_filepath) as file:
                lines = file.readlines()
            homography_master_to_ortho = np.fromstring(lines[0], sep=',').reshape(3, 3)
            saved = parse_homography_cache_fields(lines[1:])

            if saved.get('Hash') != current_master_hash:
                logger.warning("Master frame has changed. Recomputing 'master -> orthophoto' homography.")
            elif 'Ortho_Hash' not in saved or 'Matching_Hash' not in saved:
                logger.warning(
                    f"Cached 'master -> orthophoto' homography in '{homography_filepath}' predates orthophoto "
                    f"and matching-configuration provenance, so only the master frame could be validated. "
                    f"Re-run with '--recompute' if the orthophoto or the 'georef -> matching' settings have changed."
                )
                logger.info(f"Loaded 'master -> orthophoto' homography from: '{homography_filepath}'.")
                return homography_master_to_ortho, None
            elif saved['Ortho_Hash'] != current_ortho_hash:
                logger.warning("Orthophoto has changed. Recomputing 'master -> orthophoto' homography.")
            elif saved['Matching_Hash'] != current_matching_hash:
                logger.warning("Matching configuration has changed. Recomputing 'master -> orthophoto' homography.")
            else:
                logger.info(f"Loaded 'master -> orthophoto' homography from: '{homography_filepath}'.")
                return homography_master_to_ortho, None
        except Exception as e:
            logger.warning(
                f"Cannot read the cached 'master -> orthophoto' homography '{homography_filepath}' ({e}); recomputing it."
            )

    registration = compute_registration(master_frame, get_orthophoto(ortho_folder, location_id, logger), ('master', 'ortho'),
                                        location_id, config, logger)
    homography_master_to_ortho, stats_txt = registration.model.homography, registration.stats_text(('master', 'ortho'))
    try:
        with atomic_output(homography_filepath, shared=True) as tmp_filepath, open(tmp_filepath, 'w') as file:
            np.savetxt(file, homography_master_to_ortho.reshape(1, -1), fmt='%.20g', delimiter=',')
            file.write('\n# Hash of the master frame\n')
            file.write(f'Hash: {current_master_hash}\n')
            file.write('\n# Hashes of the other inputs this homography depends on\n')
            file.write(f'Ortho_Hash: {current_ortho_hash}\n')
            file.write(f'Matching_Hash: {current_matching_hash}\n')
            file.write('\n# Image matching stats\n')
            file.write(f'Stats: {stats_txt}\n')
    except Exception as e:
        logger.error(f"Failed to save 'master -> orthophoto' homography to '{homography_filepath}' due to: {e}")
        sys.exit(1)
    logger.info(f"Computed and saved 'master -> orthophoto' homography to: '{homography_filepath}'.")

    return homography_master_to_ortho, registration.dst_inliers


def compute_hash(image: np.ndarray) -> str:
    """
    Compute a hash for the given image.
    """
    return hashlib.md5(image.tobytes()).hexdigest()


def compute_file_hash(filepath: Path) -> str:
    """Compute a hash of a file's bytes, or ``'unavailable'`` if it cannot be read.

    Hashes the encoded file rather than the decoded image so that validating a cached homography
    against a multi-thousand-pixel orthophoto does not pay for a full decode.
    """
    try:
        digest = hashlib.md5()
        with open(filepath, 'rb') as file:
            for chunk in iter(lambda: file.read(1 << 20), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return 'unavailable'


def compute_matching_hash(config: dict) -> str:
    """
    Compute the cfg -> georef -> matching hash stored as Matching_Hash in the master -> orthophoto cache.

    The keys in MATCHING_PLACEMENT_DEFAULTS choose where the registration runs, not what it
    computes, yet --geo-gpu / --geo-gpu-device-id / --geo-device write them back into this block.
    Hashing them as given made every switch between machines or devices declare the shared cache
    stale, recompute the expensive registration, and overwrite it, so videos of one dataset could
    end up with different master -> orthophoto homographies. They are reset to their shipped
    defaults rather than dropped, so a cache written with the default config keeps its hash; a key
    absent from the block stays absent for the same reason.
    """
    placement = {key: value for key, value in MATCHING_PLACEMENT_DEFAULTS.items() if key in config}
    return compute_config_hash({**config, **placement})


def compute_config_hash(config: dict) -> str:
    """
    Compute a hash of a configuration block, insensitive to key ordering.
    """
    return hashlib.md5(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def parse_homography_cache_fields(lines: list) -> dict:
    """Parse the ``Key: value`` fields of a master -> orthophoto homography cache file.

    Reads fields by name rather than by line index so that adding a field does not shift the
    others, and so that a file written by an older version simply lacks the newer keys.
    """
    fields = {}
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            key, separator, value = stripped.partition(': ')
            if separator:
                fields[key] = value
    return fields


def apply_homography(input_x: np.ndarray, input_y: np.ndarray, homography: np.ndarray) -> tuple:
    """
    Convert input coordinates to output coordinates using the homography matrix.
    """
    input_points = np.column_stack((input_x, input_y)).reshape(-1, 1, 2)
    output_points = cv2.perspectiveTransform(input_points, homography).reshape(-1, 2)
    return output_points[:, 0], output_points[:, 1]


def ortho2geo(ortho_x: np.ndarray, ortho_y: np.ndarray, ortho_params: tuple) -> tuple:
    """
    Convert orthophoto coordinates to geographic coordinates.
    """
    lng0, lat0, dlng, dlat, skew_x, skew_y = ortho_params
    longitude = lng0 + dlng * ortho_x + skew_x * ortho_y
    latitude = lat0 + dlat * ortho_y + skew_y * ortho_x
    return latitude, longitude


def geo2local(latitude: np.ndarray, longitude: np.ndarray, source_crs: str, target_crs: str) -> tuple:
    """
    Convert geographic coordinates to local coordinates.
    """
    geo_coordinates_gdf = gpd.GeoDataFrame({'Latitude': latitude, 'Longitude': longitude},
        geometry=gpd.points_from_xy(longitude, latitude), crs=source_crs)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore',
            message='Conversion of an array with ndim > 0 to a scalar is deprecated',
            category=DeprecationWarning,
        )
        local_coordinates_gdf = geo_coordinates_gdf.to_crs(target_crs)
    x_local = local_coordinates_gdf.geometry.x.to_numpy()
    y_local = local_coordinates_gdf.geometry.y.to_numpy()
    return x_local, y_local


def check_crs(latitude: np.ndarray, longitude: np.ndarray, source_crs: str, target_crs: str, location_id: str,
              logger: logging.Logger) -> None:
    """Stop on a CRS setup that cannot give correct results, and warn about one that distorts distances.

    The orthophoto parameters are read as coordinates in source_crs, and the Latitude/Longitude
    columns are computed from them directly (ortho2geo). With a geographic source_crs, a value
    outside [-90, 90] or [-180, 180] means the parameters were not degrees, typically a projected
    GeoTIFF taken for WGS 84, so nothing downstream would be valid and the run stops. A projected
    source_crs still gives correct local coordinates, but Latitude/Longitude then hold its eastings
    and northings, which is warned about.

    Local_X/Local_Y, speeds, accelerations and the metric vehicle dimensions are all computed in
    target_crs, so it must be projected and in metres; otherwise the run stops. Even then, a
    projection stretches distances away from its natural origin: the shipped epsg:5186 is exact in
    South Korea but 28% long in Vienna, with no error from any library. The scale factor of
    target_crs at the median vehicle position (pyproj's get_factors) measures that distortion
    directly, for any projection, including world-wide ones such as Web Mercator whose area of use
    alone would not flag it. Beyond CRS_SCALE_TOLERANCE, a warning names the distortion and the
    site's UTM zone, once per CRS and location ID, so a batch over many videos warns once.
    """
    try:
        src, tgt = CRS.from_user_input(source_crs), CRS.from_user_input(target_crs)
    except CRSError as e:
        logger.critical(f"Invalid CRS in cfg -> georef -> transformation: {e}")
        sys.exit(1)
    finite = np.isfinite(latitude) & np.isfinite(longitude)
    if not finite.any():
        return
    lat, lon = latitude[finite], longitude[finite]

    if src.is_geographic:
        if np.abs(lat).max() > 90 or np.abs(lon).max() > 180:
            logger.critical(
                f"The orthophoto georeferencing gives coordinates such as ({lat[0]:.1f}, {lon[0]:.1f}), which are "
                f"not degrees, although source_crs '{source_crs}' is geographic. A projected orthophoto (e.g. a "
                f"GeoTIFF in a UTM zone) must be reprojected to EPSG:4326 first, e.g. "
                f"'gdalwarp -t_srs EPSG:4326 in.tif A.tif'."
            )
            sys.exit(1)
        lat0, lon0 = float(np.median(lat)), float(np.median(lon))
    else:
        if ('source', source_crs, location_id) not in _crs_warnings_issued:
            _crs_warnings_issued.add(('source', source_crs, location_id))
            logger.warning(
                f"source_crs '{source_crs}' is projected, so the Latitude/Longitude columns will hold its coordinates "
                f"rather than WGS 84 degrees. Reproject the orthophoto to EPSG:4326 and set source_crs to epsg:4326."
            )
        lon0, lat0 = Transformer.from_crs(src, 'EPSG:4326', always_xy=True).transform(
            float(np.median(lon)), float(np.median(lat)))

    if not tgt.is_projected:
        logger.critical(f"target_crs '{target_crs}' ({tgt.name}) is not a projected CRS. Local coordinates, speeds and "
                        f"dimensions need one in metres, e.g. the UTM zone of the site.")
        sys.exit(1)
    units = {axis.unit_name for axis in tgt.axis_info if abs(axis.unit_conversion_factor - 1.0) > 1e-9}
    if units:
        logger.critical(f"target_crs '{target_crs}' ({tgt.name}) is in {', '.join(sorted(units))}, but speeds and "
                        f"dimensions are computed in metres. Use a projected CRS in metres.")
        sys.exit(1)

    if (target_crs, location_id) in _crs_warnings_issued:
        return
    try:
        factors = Proj(tgt).get_factors(lon0, lat0)
        scales = [factors.meridional_scale, factors.parallel_scale]
    except Exception as e:
        logger.info(f"Could not compute the scale factor of target_crs '{target_crs}' at ({lat0:.4f}, {lon0:.4f}): {e}")
        return
    scale = max(scales, key=lambda s: abs(s - 1) if np.isfinite(s) else np.inf)
    if np.isfinite(scale) and abs(scale - 1) <= CRS_SCALE_TOLERANCE:
        return
    _crs_warnings_issued.add((target_crs, location_id))
    try:
        utm = query_utm_crs_info(datum_name='WGS 84', area_of_interest=AreaOfInterest(lon0, lat0, lon0, lat0))
        suggestion = f", e.g. its UTM zone: --set target_crs=epsg:{utm[0].code}" if utm else ""
    except Exception:
        suggestion = ""
    effect = (f"{'stretches' if scale > 1 else 'shrinks'} distances by {abs(scale - 1):.1%}" if np.isfinite(scale)
              else "cannot represent distances")
    logger.warning(
        f"target_crs '{target_crs}' ({tgt.name}) {effect} at location '{location_id}' ({lat0:.4f}, {lon0:.4f}), and "
        f"Local_X/Local_Y, speeds, accelerations and vehicle dimensions with them. Set a projected CRS for this "
        f"area in cfg -> georef -> transformation -> target_crs{suggestion}."
    )


def ortho2local(ortho_x: np.ndarray, ortho_y: np.ndarray, ortho_params: tuple, source_crs: str, target_crs: str) -> tuple:
    """
    Convert orthophoto coordinates to local coordinates.
    """
    latitude, longitude = ortho2geo(ortho_x, ortho_y, ortho_params)
    x_local, y_local = geo2local(latitude, longitude, source_crs, target_crs)
    return x_local, y_local


def frame2local(points_px: np.ndarray, model: PlanarModel | np.ndarray, ortho_params: tuple, source_crs: str, target_crs: str) -> np.ndarray:
    """
    Convert frame coordinates to local coordinates.

    `model` is the reference frame -> orthophoto PlanarModel, or a plain 3x3 homography.
    """
    if not isinstance(model, PlanarModel):
        model = PlanarModel(np.asarray(model, dtype=np.float64))
    x_ortho, y_ortho = model.apply(points_px).T
    x_local, y_local = ortho2local(x_ortho, y_ortho, ortho_params, source_crs, target_crs)

    return np.array([x_local, y_local]).T


def convert_dimensions(track_ids: np.ndarray, veh_dim_px: np.ndarray, frame_size: tuple, model: PlanarModel | np.ndarray,
                       ortho_params: tuple, source_crs: str, target_crs: str) -> tuple:
    """
    Convert dimensions from pixels to meters, at the centre of the reference frame.

    `model` is the reference frame -> orthophoto PlanarModel, or a plain 3x3 homography.
    """
    veh_length_px, veh_width_px = veh_dim_px.T
    veh_length_real = np.full(len(veh_length_px), np.nan)
    veh_width_real = np.full(len(veh_width_px), np.nan)
    p1_px = np.array([frame_size[1] / 2, frame_size[0] / 2])

    unique_track_ids = np.unique(track_ids)
    for track_id in unique_track_ids:
        indices = track_ids == track_id
        length_px = veh_length_px[indices][0]
        width_px = veh_width_px[indices][0]

        if not np.isnan(length_px) and not np.isnan(width_px):
            p2_px = p1_px + [0, width_px / 2]
            p3_px = p1_px + [length_px / 2, 0]
            points_px = np.array([p1_px, p2_px, p3_px])
            points_real = frame2local(points_px, model, ortho_params, source_crs, target_crs)
            p1, p2, p3 = points_real

            length_real = 2 * np.linalg.norm(p1 - p3)
            width_real = 2 * np.linalg.norm(p1 - p2)

            veh_length_real[indices] = length_real
            veh_width_real[indices] = width_real

    return veh_length_real, veh_width_real


def calculate_visibility(track_ids: np.ndarray, bbox_unstab: np.ndarray, frame_size: tuple, visibility_margin: int = 4) -> np.ndarray:
    """
    Determine the visibility of the vehicle in the frame.
    A vehicle is considered visible if its bounding box is inside the frame with a margin.
    """
    x_unstab, y_unstab, w_unstab, h_unstab = bbox_unstab.T
    frame_width, frame_height = frame_size[1], frame_size[0]
    visibility = np.zeros(len(track_ids), dtype=bool)

    unique_track_ids = np.unique(track_ids)
    for track_id in unique_track_ids:
        indices = track_ids == track_id
        x, y, w, h = x_unstab[indices], y_unstab[indices], w_unstab[indices], h_unstab[indices]

        visible_x = (x - w / 2 > visibility_margin) & (x + w / 2 < frame_width - visibility_margin - 1)
        visible_y = (y - h / 2 > visibility_margin) & (y + h / 2 < frame_height - visibility_margin - 1)

        visibility[indices] = visible_x & visible_y

    return visibility


def compute_kinematics(track_ids: np.ndarray, frame_num: np.ndarray, x_local: np.ndarray, y_local: np.ndarray, visibility: np.ndarray,
                       fps: float, filter_type: str, kernel_size: int,
                       is_interpolated: np.ndarray = None, conversion_factor: float = 3.6) -> tuple:
    """Compute vehicle speed and acceleration from real (non-interpolated) detections only."""
    speed = np.full(len(track_ids), np.nan)
    acceleration = np.full(len(track_ids), np.nan)

    unique_track_ids = np.unique(track_ids)
    for track_id in unique_track_ids:
        indices = np.where(track_ids == track_id)[0]
        real_mask = (is_interpolated[indices] == 0) if is_interpolated is not None else np.ones(len(indices), dtype=bool)
        visible_real = visibility[indices] & real_mask

        if sum(visible_real) >= 3:
            frames = frame_num[indices][visible_real]
            x_coords = x_local[indices][visible_real]
            y_coords = y_local[indices][visible_real]

            x_interp, y_interp, present_indices = interpolate_missing_points(frames, x_coords, y_coords)
            speed_values = compute_speed(x_interp, y_interp, fps)
            speed_values = apply_filter(speed_values, kernel_size, filter_type)
            acceleration_values = compute_acceleration(speed_values, fps)

            speed_values *= conversion_factor
            speed_values = np.insert(speed_values, 0, np.nan)
            acceleration_values = np.insert(acceleration_values, 0, [np.nan] * 2)

            speed[indices[visible_real]] = speed_values[present_indices]
            acceleration[indices[visible_real]] = acceleration_values[present_indices]

    return speed, acceleration


def interpolate_missing_points(frames: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple:
    """
    Interpolate missing points in the trajectory.
    """
    x_interpolated = [x[0]]
    y_interpolated = [y[0]]
    point_presence = [1]
    previous_frame = frames[0]

    for i in range(1, len(frames)):
        current_frame = frames[i]
        frame_diff = current_frame - previous_frame

        if frame_diff > 1:
            x_diff = (x[i] - x[i - 1]) / frame_diff
            y_diff = (y[i] - y[i - 1]) / frame_diff
            for step in range(1, frame_diff):
                x_interpolated.append(x[i - 1] + step * x_diff)
                y_interpolated.append(y[i - 1] + step * y_diff)
                point_presence.append(0)

        x_interpolated.append(x[i])
        y_interpolated.append(y[i])
        point_presence.append(1)
        previous_frame = current_frame

    present_point_indices = np.nonzero(point_presence)[0]

    return x_interpolated, y_interpolated, present_point_indices


def compute_speed(x: np.ndarray, y: np.ndarray, fps: float) -> np.ndarray:
    """
    Compute the speed using a simple numerical differentiation method.
    """
    delta_x = np.diff(x)
    delta_y = np.diff(y)
    speed = np.sqrt(delta_x**2 + delta_y**2) * fps
    return speed


def compute_acceleration(speed: np.ndarray, fps: float) -> np.ndarray:
    """
    Compute the acceleration using a simple numerical differentiation method.
    """
    delta_speed = np.diff(speed)
    acceleration = delta_speed * fps
    return acceleration


def apply_filter(data: np.ndarray, kernel_size: int, filter_type: str = 'gaussian') -> np.ndarray:
    """
    Apply a filter to the data.
    """
    if filter_type == 'gaussian':
        return gaussian_filter1d(data, kernel_size, mode='reflect', truncate=3.0)
    elif filter_type == 'savgol':
        window_length = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        polyorder = 2
        return savgol_filter(data, window_length=window_length, polyorder=polyorder, mode='nearest')
    else:
        raise ValueError(f"Invalid filter type: '{filter_type}'. Supported types: 'gaussian', 'savgol'.")


def create_and_format_georeferenced_df(track_id, timestamps, frame_num, x_stab_ortho, y_stab_ortho, x_local, y_local,
                                       latitude, longitude, veh_dim_real, class_id, v_speed, v_acceleration,
                                       road_section, lane_number, visibility, min_traj_length,
                                       is_interpolated=None, *, logger) -> pd.DataFrame:
    """Create and format the georeferenced data as a DataFrame."""
    try:
        data = {
            'Vehicle_ID': track_id,
            'Timestamp': timestamps if timestamps.size > 0 else None,
            'Frame_Number': frame_num,
            'Ortho_X': x_stab_ortho,
            'Ortho_Y': y_stab_ortho,
            'Local_X': x_local,
            'Local_Y': y_local,
            'Latitude': latitude,
            'Longitude': longitude,
            'Vehicle_Length': veh_dim_real[0],
            'Vehicle_Width': veh_dim_real[1],
            'Vehicle_Class': class_id,
            'Vehicle_Speed': v_speed,
            'Vehicle_Acceleration': v_acceleration,
            'Road_Section': road_section,
            'Lane_Number': lane_number,
            'Visibility': visibility,
            'Is_Interpolated': is_interpolated,
        }

        georeferenced_df = pd.DataFrame({k: v for k, v in data.items() if v is not None})

        georeferenced_df['Ortho_X'] = np.round(georeferenced_df['Ortho_X'], 1)
        georeferenced_df['Ortho_Y'] = np.round(georeferenced_df['Ortho_Y'], 1)
        georeferenced_df['Local_X'] = np.round(georeferenced_df['Local_X'], 2)
        georeferenced_df['Local_Y'] = np.round(georeferenced_df['Local_Y'], 2)
        georeferenced_df['Longitude'] = np.round(georeferenced_df['Longitude'], 7)
        georeferenced_df['Latitude'] = np.round(georeferenced_df['Latitude'], 7)
        georeferenced_df['Vehicle_Length'] = np.round(georeferenced_df['Vehicle_Length'], 2)
        georeferenced_df['Vehicle_Width'] = np.round(georeferenced_df['Vehicle_Width'], 2)
        georeferenced_df['Vehicle_Speed'] = np.round(georeferenced_df['Vehicle_Speed'], 1)
        georeferenced_df['Vehicle_Acceleration'] = np.round(georeferenced_df['Vehicle_Acceleration'], 2)
        georeferenced_df['Visibility'] = georeferenced_df['Visibility'].astype('int')
        if 'Is_Interpolated' in georeferenced_df.columns:
            georeferenced_df['Is_Interpolated'] = georeferenced_df['Is_Interpolated'].astype('int')

        if 'Lane_Number' in georeferenced_df.columns:
            georeferenced_df['Lane_Number'] = georeferenced_df['Lane_Number'].apply(lambda x: str(int(x)) if pd.notna(x) else '')

        if min_traj_length > 0:
            vehicle_count_before = len(georeferenced_df['Vehicle_ID'].unique())
            if 'Is_Interpolated' in georeferenced_df.columns:
                georeferenced_df = georeferenced_df.groupby('Vehicle_ID').filter(
                    lambda x: (x['Is_Interpolated'] == 0).sum() >= min_traj_length
                )
            else:
                georeferenced_df = georeferenced_df.groupby('Vehicle_ID').filter(lambda x: len(x) >= min_traj_length)
            vehicle_count_after = len(georeferenced_df['Vehicle_ID'].unique())
            vehicle_count_removed = vehicle_count_before - vehicle_count_after
            if vehicle_count_removed > 0:
                logger.info(f"Removed {vehicle_count_removed} vehicles with fewer than {min_traj_length} detected points.")

        logger.info("Georeferenced DataFrame successfully created and formatted.")
        return georeferenced_df

    except Exception as e:
        logger.error(f"Error creating and formatting georeferenced DataFrame due to: {e}")
        sys.exit(1)


def save_georeferenced_data(source: Path, georeferenced_df: pd.DataFrame, logger: logging.Logger, output_cfg: dict = None) -> None:
    """
    Save the georeferenced data to a CSV file.

    Written atomically and after the homography: batch treats an existing CSV as a finished
    georeferencing, so it must only appear once it is complete.
    """
    georeferenced_results_filepath = build_result_path(source, 'georeferenced', output_cfg)
    get_output_dir(source, output_cfg).mkdir(parents=True, exist_ok=True)
    with atomic_output(georeferenced_results_filepath) as tmp_filepath:
        georeferenced_df.to_csv(tmp_filepath, index=False)
    logger.info(f"Georeferenced data saved to: '{georeferenced_results_filepath}'.")


def save_homography(source: Path, model: PlanarModel | np.ndarray, logger: logging.Logger, output_cfg: dict = None) -> None:
    """
    Save the reference frame -> orthophoto map to the '_geo_transf' .txt file.

    The first line holds the 3x3 homography, row by row, as before v1.8.0. When the model carries a
    radial lens-distortion term, the homography acts on undistorted reference pixels, and a '#'
    comment after it records k1, k2 and the frame size (np.loadtxt skips it).
    """
    if not isinstance(model, PlanarModel):
        model = PlanarModel(np.asarray(model, dtype=np.float64))
    footer = ''
    if model.has_distortion:
        footer = (f"Radial distortion of the reference frame, removed before the homography: k1={model.k1!r}, k2={model.k2!r}, "
                  f"frame_size={model.width}x{model.height}; q_u = q (1 + k1 r^2 + k2 r^4), q relative to the frame centre "
                  f"in units of half the frame width")
    geo_transf_filepath = build_result_path(source, 'geo_transformations', output_cfg)
    get_output_dir(source, output_cfg).mkdir(parents=True, exist_ok=True)
    try:
        with atomic_output(geo_transf_filepath) as tmp_filepath:
            np.savetxt(tmp_filepath, model.homography.reshape(1, -1), fmt='%.20g', delimiter=',', footer=footer)
    except Exception as e:
        logger.error(f"Failed to save 'reference -> orthophoto' homography '{geo_transf_filepath}' due to: {e}")
        sys.exit(1)
    logger.info(f"Homography 'reference -> orthophoto' saved to: '{geo_transf_filepath}'.")


def add_georeferencing_args(group) -> dict:
    """
    Register the shared georeferencing CLI flags on the given argparse group.

    Used by both ``geotrax georeference`` and ``geotrax batch`` so the two expose an identical
    set of georeferencing options. Every flag defaults to ``None``; the returned ``dest -> CfgArg``
    map tells ``sync_args_with_config`` which config key each one stands for.
    """
    paths = {}
    add_cfg_arg(group, "--ortho-folder", "-orf", type=Path, cfg='input.ortho_folder', paths=paths, coerce=Path,
                help="Custom path to the folder with orthophotos (.png, .tif, .txt).",
                default_note="then 'ORTHOPHOTOS' at the same level as 'PROCESSED' in 'input'")
    add_cfg_arg(group, "--geo-source", "-gs", choices=['metadata-tif', 'text-file', 'center-text-file'],
                cfg='georef.processing.geo_source', paths=paths,
                help="Source of georeferencing parameters.", default_note="then auto-detect")
    add_cfg_arg(group, "--ref-frame", "-rf", type=int, cfg='georef.processing.ref_frame', paths=paths,
                help="Reference frame number (must match stabilization setting).")
    add_cfg_arg(group, "--no-master", "-nm", action="store_const", const=True,
                cfg='georef.processing.use_master', paths=paths, invert=True, default_note=None,
                help="Disable the master frame approach regardless of config. When not set, cfg -> georef -> processing -> use_master applies.")
    add_cfg_arg(group, "--master-folder", "-mf", type=Path, cfg='input.master_folder', paths=paths, coerce=Path,
                help="Custom path to the folder containing master frame files (.png).",
                default_note="then '<ortho-folder>/master_frames'")
    add_cfg_arg(group, "--recompute", "-r", action="store_const", const=True,
                cfg='georef.processing.recompute', paths=paths,
                help="Force recompute master->ortho homography even if cached.")
    add_cfg_arg(group, "--segmentation-folder", "-osf", type=Path, cfg='input.segmentation_folder', paths=paths, coerce=Path,
                help="Path to the folder with lane segmentation CSV files (used for lane assignment during georeferencing); the corresponding overlay PNGs are also used as plot backgrounds when segmentation plotting is enabled.",
                default_note="then '<ortho-folder>/segmentations'")
    add_cfg_arg(group, "--geo-gpu", "-gg", action=argparse.BooleanOptionalAction, cfg='georef.matching.gpu', paths=paths,
                help="CUDA-accelerate georeferencing image registration (requires --geo-detector orb / cfg -> georef -> matching -> detector_name: orb AND a CUDA-enabled OpenCV build; no CPU fallback).")
    add_cfg_arg(group, "--geo-gpu-device-id", "-ggid", type=int, cfg='georef.matching.gpu_device_id', paths=paths,
                help="CUDA device index used when georeferencing GPU is enabled.")
    add_cfg_arg(group, "--geo-detector", "-gdet", choices=DETECTOR_CHOICES, cfg='georef.matching.detector_name', paths=paths,
                help="Georeferencing registration detector. Classical (OpenCV): orb, sift, rsift, brisk, kaze, akaze. Learning-based (kornia, use --geo-device): xfeat, disk, dedode, keynet, loftr. CAUTION: the reference frame is registered against a north-up orthophoto, so the pair can differ by an arbitrary rotation - only keynet and the classical detectors are rotation invariant. Orthophotos are also very large; lower cfg -> georef -> matching -> downsample_ratio before using a learned detector.")
    add_cfg_arg(group, "--geo-refine", action=argparse.BooleanOptionalAction, cfg='georef.refinement.enabled', paths=paths,
                help="Refine each georeferencing registration by guided matching over the whole frame (--no-geo-refine: use the MAGSAC++ estimate as it is, without the road fit and the lens distortion).")
    add_cfg_arg(group, "--geo-distortion", choices=list(DISTORTION_MODES), cfg='georef.distortion.mode', paths=paths,
                help="Radial lens distortion of the drone camera, estimated with each refined registration: 'none', 'estimate' (always), or 'auto' (kept only where it improves the fit).")
    add_cfg_arg(group, "--geo-device", "-gdev", choices=DEVICE_CHOICES, cfg='georef.matching.device', paths=paths,
                help="Torch device for the learning-based georeferencing detectors/matchers ('auto' picks cuda > mps > cpu); ignored by the classical detectors and independent of --geo-gpu (OpenCV CUDA).")
    return paths


def _build_parser() -> tuple:
    """
    Build the georeference parser and its ``dest -> CfgArg`` map.

    Split out of ``parse_cli_args`` so that the documentation site renders its CLI reference
    from the same parser the command uses (see docs/_scripts/gen_reference.py).
    """
    parser = argparse.ArgumentParser(description="Georeferencing the tracking data using orthophotos.")

    parser.add_argument("source", type=Path, help="Path to the input video file.")

    optional = parser.add_argument_group('Optional arguments')
    cfg_paths = add_common_args(optional)

    georef = parser.add_argument_group('Georeferencing arguments')
    cfg_paths |= add_georeferencing_args(georef)

    return parser, cfg_paths


def parse_cli_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """
    parser, cfg_paths = _build_parser()
    return finalize_cli_args(parser, cfg_paths)


def main() -> None:
    """
    Command-line entry point.
    """
    args = parse_cli_args()
    logger = setup_logger(__name__, args.verbose, args.log_path)

    georeference(args, logger)


if __name__ == '__main__':
    main()
