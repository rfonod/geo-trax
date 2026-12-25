#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""
accuracy.py - Report how well each location's master frame is registered to its orthophoto.

A registration is pinned down where its inliers lie and extrapolated elsewhere, so the error of the
georeferenced positions grows with the distance to the nearest inlier. This command reads the
registrations cached by 'geotrax georeference' and draws one map per location, with the visible road
colored by that distance, plus a table with one row per location. Nothing is registered again.

Usage:
  geotrax accuracy <input> [options]

Arguments:
  input : A cached registration ('<location>_registration.json'), or a folder that holds them: the
          master frames folder, or the orthophoto folder with its 'master_frames' sub-folder.

Options:
  -h, --help                          : Show this help message and exit.
  -orf, --ortho-folder <path>         : Folder with the orthophotos and their georeferencing files. Defaults to
                                        cfg -> input -> ortho_folder, then the folder above the registrations.
  -osf, --segmentation-folder <path>  : Folder with the lane segmentation files (.csv). Defaults to
                                        cfg -> input -> segmentation_folder, then '<ortho-folder>/segmentations'.
  -gs, --geo-source <str>             : Source of the georeferencing parameters (metadata-tif, text-file,
                                        center-text-file). Defaults to cfg -> georef -> processing -> geo_source,
                                        then auto-detect.
  -c, --cfg <path>                    : Pipeline config. Defaults to the bundled config.
  -st, --set <KEY=VALUE>              : Override a pipeline config value for this run; repeat for more than one.
  -of, --output-folder <str>          : Folder for the reports: a bare name creates a sub-folder next to the
                                        registrations. Defaults to cfg -> output -> folder.
  -lp, --log-path <str>               : Where to write logs: a directory or a full file path; defaults to a
                                        platform-specific log directory.
  -v, --verbose                       : Also show INFO messages on the console (default: warnings and key notices only).

Examples:
  1. Report on every location of a project with the default folder layout:
     geotrax accuracy path/to/ORTHOPHOTOS

  2. Report on one location, with the orthophotos and segmentations in other folders:
     geotrax accuracy data/master_frames/U_registration.json -orf data/orthophotos -osf data/segmentations

Output:
  '<location>_accuracy.png'   : The map: the part of the orthophoto the master frame shows, colored by the distance
                                to the nearest inlier (strong on the road, pale elsewhere), and the inliers.
  'registration_accuracy.csv' : One row per location: inliers, RMS residual, lens distortion, how much of the frame
                                the inliers cover, and the share of the visible road per distance class. It covers
                                the locations of the latest run only: each run replaces the table.

Notes:
  - The offsets given next to the distance classes are not measured at the location. They are the median offsets
    of road features held out from the fit at the 20 Songdo locations (orthophotos of 0.03 m per pixel), and leave
    out the position error of the orthophoto itself.
  - The report covers the master frame -> orthophoto step, which all videos of a location share. Each video adds its
    own reference frame -> master frame registration, whose coverage 'geotrax georeference' logs.
  - The road is the area of the lane polygons in the segmentation file. Without that file, the whole visible frame
    counts instead.
  - Registrations made with '--no-geo-refine' or '--no-master' are not cached with their inliers, so they cannot be
    reported on.
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from geotrax.georeference import (
    REGISTRATION_CACHE_SUFFIX,
    REGISTRATION_CACHE_VERSION,
    build_road_region,
    check_crs,
    compute_file_hash,
    compute_hash,
    get_geo_params_source,
    get_ortho_parameters,
    get_road_section_lane_geometry,
    ortho2geo,
    ortho2local,
    validate_refinement_config,
)
from geotrax.utils.cli_utils import add_cfg_arg, add_common_args, finalize_cli_args
from geotrax.utils.config_utils import load_config, sync_args_with_config
from geotrax.utils.file_utils import atomic_output, get_output_dir, is_sidecar_file
from geotrax.utils.logging_utils import setup_logger
from geotrax.utils.registration import PlanarModel, inlier_coverage

# Upper limits (m) of the classes of distance to the nearest inlier; the last class is open-ended.
DISTANCE_LIMITS_M = (5, 10, 25, 50)

# Median offset (m) of held-out road features per class, over the 20 Songdo locations; see the
# "Accuracy report" section of docs/guides/accuracy.md for how it was measured.
TYPICAL_OFFSETS_M = (0.04, 0.06, 0.14, 0.30, 0.56)

# One color per class, light (near an inlier) to dark (far from any): one hue with even lightness steps.
CLASS_COLORS = ('#84b9f3', '#519ced', '#2370cd', '#0f4a96', '#0b2a57')

# Positions along the longer side of the map at which the distance is evaluated.
MAP_SAMPLES = 900

TABLE_NAME = 'registration_accuracy.csv'


@dataclass
class CachedRegistration:
    """A master frame -> orthophoto registration as cached by geotrax georeference."""

    location_id: str
    model: PlanarModel
    inliers_master: np.ndarray
    inliers_ortho: np.ndarray
    info: dict = field(repr=False)


@dataclass
class DistanceMap:
    """Distance to the nearest inlier over the part of the orthophoto that the master frame shows.

    ``distance`` is in metres on a regular grid of orthophoto positions, NaN where the master frame
    does not reach. ``counted`` marks the part that the shares are computed over: the road, or the
    whole visible frame without a segmentation file (``on_road`` False). ``extent`` is the grid's
    (left, right, top, bottom) in orthophoto pixels, and ``outline`` the frame's border on it.
    """

    distance: np.ndarray
    counted: np.ndarray
    extent: tuple
    outline: np.ndarray
    metres_per_px: float
    on_road: bool


def class_labels() -> list[str]:
    """Return the names of the distance classes, e.g. '5-10 m'."""
    lower = (0, *DISTANCE_LIMITS_M[:-1])
    return [f'{lo}-{hi} m' for lo, hi in zip(lower, DISTANCE_LIMITS_M, strict=True)] + [
        f'over {DISTANCE_LIMITS_M[-1]} m'
    ]


def find_registrations(source: Path, logger: logging.Logger) -> list[Path]:
    """Resolve *source* (a cached registration, or a folder holding them) to the files to report on.

    A folder is searched itself, then its 'master_frames' sub-folder, so both the master frames
    folder and the orthophoto folder above it can be given. The '._*' files that macOS writes on some
    drives are left out.
    """
    if source.is_file():
        if source.name.endswith(REGISTRATION_CACHE_SUFFIX):
            return [source]
        logger.critical(f"'{source}' is not a cached registration ('<location>{REGISTRATION_CACHE_SUFFIX}').")
        sys.exit(1)
    if not source.is_dir():
        logger.critical(f"Input '{source}' does not exist.")
        sys.exit(1)
    for folder in (source, source / 'master_frames'):
        files = sorted(f for f in folder.glob(f'*{REGISTRATION_CACHE_SUFFIX}') if not is_sidecar_file(f))
        if files:
            return files
    logger.critical(
        f"No cached registrations ('<location>{REGISTRATION_CACHE_SUFFIX}') found in '{source}'. "
        f"'geotrax georeference' writes them to the master frames folder, unless it runs with "
        f"--no-geo-refine or --no-master."
    )
    sys.exit(1)


def default_ortho_folder(registration: Path) -> Path:
    """Return the folder above the folder of a cached registration, which by default holds the orthophotos.

    Where that folder, as given, has no orthophoto of the location, symbolic links are followed: a linked
    master frames folder may lie next to the orthophotos, or point to one that does.
    """
    orthophoto = registration.name.removesuffix(REGISTRATION_CACHE_SUFFIX) + '.png'
    as_given = Path(os.path.abspath(registration)).parent.parent
    return next((f for f in (as_given, registration.resolve().parent.parent) if (f / orthophoto).exists()), as_given)


def read_registration(filepath: Path, logger: logging.Logger) -> CachedRegistration | None:
    """Read a cached registration, or return None, with the reason logged, when it cannot be used."""
    try:
        with open(filepath) as file:
            info = json.load(file)
        if info.get('format_version') != REGISTRATION_CACHE_VERSION:
            logger.error(f"'{filepath}' has another format version; run 'geotrax georeference' again to renew it.")
            return None
        width, height = info['frame_size']
        model = PlanarModel(np.array(info['homography'], dtype=np.float64), info['k1'], info['k2'], width, height)
        master = np.array(info['inliers_master'], dtype=np.float64).reshape(-1, 2)
        ortho = np.array(info['inliers_ortho'], dtype=np.float64).reshape(-1, 2)
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.error(f"Could not read the cached registration '{filepath}': {e}")
        return None
    if not len(ortho):
        logger.error(f"'{filepath}' holds no inliers.")
        return None
    return CachedRegistration(filepath.name.removesuffix(REGISTRATION_CACHE_SUFFIX), model, master, ortho, info)


def frame_outline(model: PlanarModel, samples: int = 50) -> np.ndarray:
    """Return the border of the master frame in orthophoto pixels, shape (N, 2).

    Each side is sampled, since lens distortion bends it.
    """
    t = np.linspace(0, 1, samples, endpoint=False)
    zero, one = np.zeros_like(t), np.ones_like(t)
    border = np.vstack([np.column_stack(side) for side in ((t, zero), (one, t), (1 - t, one), (zero, 1 - t))])
    return model.apply(border * [model.width, model.height])


def compute_distance_map(
    registration: CachedRegistration,
    ortho_size: tuple,
    ortho_params: tuple,
    segmentation: pd.DataFrame,
    config: dict,
    logger: logging.Logger,
) -> DistanceMap | None:
    """Measure the distance to the nearest inlier, in target_crs metres, over the visible frame.

    ``ortho_size`` is the orthophoto's (width, height) in pixels. Without a segmentation file the
    whole visible frame counts as road. Returns None, with the reason logged, when the master frame shows
    no road on the orthophoto.
    """
    location_id = registration.location_id
    crs = config['transformation']['source_crs'], config['transformation']['target_crs']
    outline = frame_outline(registration.model)
    left, top = np.maximum(outline.min(axis=0), 0)
    right, bottom = np.minimum(outline.max(axis=0), ortho_size)
    if right <= left or bottom <= top:
        logger.error(f"The registration of location '{location_id}' places the master frame outside the orthophoto.")
        return None
    cell = max(right - left, bottom - top) / MAP_SAMPLES
    x, y = np.meshgrid(np.arange(left + cell / 2, right, cell), np.arange(top + cell / 2, bottom, cell))
    visible = shapely.contains_xy(shapely.make_valid(Polygon(outline)), x, y)
    counted = visible
    if not segmentation.empty:
        road = build_road_region(segmentation, config, ortho_params, location_id, logger)
        counted = visible & road.contains(np.column_stack((x.ravel(), y.ravel()))).reshape(x.shape)
    if not counted.any():
        logger.error(f"The master frame of location '{location_id}' shows no road of its segmentation file.")
        return None

    inliers = registration.inliers_ortho
    check_crs(*ortho2geo(inliers[:, 0], inliers[:, 1], ortho_params), *crs, location_id, logger)
    tree = cKDTree(np.column_stack(ortho2local(inliers[:, 0], inliers[:, 1], ortho_params, *crs)))
    distance = np.full(x.shape, np.nan)
    distance[visible] = tree.query(np.column_stack(ortho2local(x[visible], y[visible], ortho_params, *crs)))[0]

    middle = np.array([(left + right) / 2, (top + bottom) / 2])
    corner = np.array([middle, middle + [1, 0], middle + [0, 1]])
    local = np.column_stack(ortho2local(corner[:, 0], corner[:, 1], ortho_params, *crs))
    metres_per_px = float(np.sqrt(abs(np.linalg.det(local[1:] - local[0]))))
    extent = (left, left + cell * x.shape[1], top, top + cell * x.shape[0])
    return DistanceMap(distance, counted, extent, outline, metres_per_px, not segmentation.empty)


def summarize(
    registration: CachedRegistration,
    distance_map: DistanceMap,
    ortho_params: tuple,
    segmentation: pd.DataFrame,
    config: dict,
    logger: logging.Logger,
) -> dict:
    """Return the location's row of the summary table.

    The RMS residual is that of the inliers the registration was accepted with, so it tells how
    closely they fit, not how large the error is away from them.
    """
    model, info = registration.model, registration.info
    crs = config['transformation']['source_crs'], config['transformation']['target_crs']
    mapped, matched = (
        np.column_stack(ortho2local(points[:, 0], points[:, 1], ortho_params, *crs))
        for points in (model.apply(registration.inliers_master), registration.inliers_ortho)
    )
    road_share = np.nan
    if not segmentation.empty:
        road = build_road_region(segmentation, config, ortho_params, registration.location_id, logger)
        road_share = road.contains(registration.inliers_ortho).mean()
    grid = config.get('coverage', {}).get('grid', 6), config.get('coverage', {}).get('min_points_per_cell', 3)
    coverage = inlier_coverage(registration.inliers_master, model.width, model.height, *grid)
    measured = distance_map.distance[distance_map.counted]
    classes = np.bincount(np.digitize(measured, DISTANCE_LIMITS_M), minlength=len(CLASS_COLORS)) / len(measured)
    return {
        'Location': registration.location_id,
        'Inliers': info.get('inliers', len(registration.inliers_ortho)),
        'Inliers_On_Road': round(float(road_share), 3),
        'RMS_Residual_m': round(float(np.sqrt(((mapped - matched) ** 2).sum(axis=1).mean())), 3),
        'k1': round(model.k1, 5),
        'k2': round(model.k2, 5),
        'Frame_Hull_Share': round(coverage['hull_share'], 3),
        'Frame_Cell_Share': round(coverage['cell_share'], 3),
        'Area': 'road' if distance_map.on_road else 'frame',
        **{
            f"Share_{label.replace(' m', 'm').replace(' ', '_').replace('-', '_')}": round(float(share), 4)
            for label, share in zip(class_labels(), classes, strict=True)
        },
        'Max_Distance_m': round(float(measured.max()), 1),
        'Fit': info.get('road_note') or info.get('method', ''),
    }


def scale_bar_length(width_m: float) -> int:
    """Return a round length (m) of at most a quarter of the map's width for its scale bar."""
    return max((n for n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if n <= width_m / 4), default=1)


def draw_report(
    registration: CachedRegistration, distance_map: DistanceMap, row: dict, orthophoto: np.ndarray
) -> Figure:
    """Draw the map and, beside it, the distance classes and the key figures of the registration.

    ``orthophoto`` is the whole image in grayscale. It is lightened, so that the class colors keep
    their order against it.
    """
    left, right, top, bottom = distance_map.extent
    crop = orthophoto[int(top) : int(np.ceil(bottom)), int(left) : int(np.ceil(right))]
    shrink = min(1.0, 2 * MAP_SAMPLES / max(crop.shape))
    crop = cv2.resize(crop, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)

    map_width = 7.6
    height = max(map_width * (bottom - top) / (right - left), 5.2)
    figure = Figure(figsize=(map_width + 4.2, height + 0.2), facecolor='white')
    total_width, total_height = figure.get_size_inches()
    ax = figure.add_axes((0.1 / total_width, 0.1 / total_height, map_width / total_width, height / total_height))
    ax.imshow(128 + crop / 2, cmap='gray', vmin=0, vmax=255, extent=(left, right, bottom, top))
    classes = np.where(
        np.isfinite(distance_map.distance), np.digitize(distance_map.distance, DISTANCE_LIMITS_M), np.nan
    )
    ax.imshow(
        classes,
        cmap=ListedColormap(CLASS_COLORS),
        vmin=-0.5,
        vmax=len(CLASS_COLORS) - 0.5,
        alpha=np.where(distance_map.counted, 0.85, 0.25),
        interpolation='nearest',
        extent=(left, right, bottom, top),
    )
    ax.plot(*np.vstack((distance_map.outline, distance_map.outline[:1])).T, color='#191919', linewidth=1)
    ax.scatter(*registration.inliers_ortho.T, s=1.6, color='#f47230', linewidths=0)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_axis_off()

    length_m = scale_bar_length((right - left) * distance_map.metres_per_px)
    length_px = length_m / distance_map.metres_per_px
    x0, y0 = left + 0.03 * (right - left), bottom - 0.03 * (bottom - top)
    ax.plot([x0, x0 + length_px], [y0, y0], color='#191919', linewidth=3, solid_capstyle='butt')
    ax.annotate(
        f'{length_m} m',
        (x0 + length_px / 2, y0),
        xytext=(0, 4),
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=9,
        color='#191919',
        bbox={'facecolor': 'white', 'alpha': 0.7, 'pad': 1, 'linewidth': 0},
    )

    panel = figure.add_axes(((map_width + 0.35) / total_width, 0, 3.75 / total_width, 1))
    panel.set_xlim(0, 3.75)
    panel.set_ylim(total_height, 0)
    panel.set_axis_off()

    def write(x: float, y: float, text: str, size: float = 9, color: str = '#191919', **style: object) -> None:
        panel.text(x, y, text, **{'fontsize': size, 'color': color, 'va': 'center', **style})

    area = 'visible road' if distance_map.on_road else 'visible frame'
    write(0, 0.35, f'Location {registration.location_id}', 14, weight='bold')
    write(0, 0.65, 'Master frame registered to the orthophoto', color='#666666')
    write(0, 1.12, 'Distance to the\nnearest inlier', color='#666666')
    write(2.25, 1.12, f"Share of the\n{area}", color='#666666', ha='right')
    write(3.7, 1.12, 'Typical offset\nat Songdo*', color='#666666', ha='right')
    shares = [value for key, value in row.items() if key.startswith('Share_')]
    for k, (label, share, offset) in enumerate(zip(class_labels(), shares, TYPICAL_OFFSETS_M, strict=True)):
        y = 1.55 + 0.27 * k
        panel.add_patch(Rectangle((0, y - 0.08), 0.24, 0.16, facecolor=CLASS_COLORS[k], alpha=0.85, linewidth=0))
        write(0.34, y, label)
        write(2.25, y, '<0.1%' if 0 < share < 0.001 else f'{share:.1%}', ha='right')
        write(3.7, y, f'{offset:.2f} m', ha='right')
    panel.scatter([0.12], [3.02], s=14, color='#f47230', linewidths=0)
    write(0.34, 3.02, 'Inlier: feature matched in both images')

    on_road = '' if np.isnan(row['Inliers_On_Road']) else f", {row['Inliers_On_Road']:.0%} on the road"
    distortion = f"k1 = {row['k1']:+.4f}, k2 = {row['k2']:+.4f}" if registration.model.has_distortion else 'none fitted'
    facts = (
        ('Inliers', f"{row['Inliers']:,}{on_road}"),
        ('RMS residual', f"{row['RMS_Residual_m']:.3f} m"),
        ('Farthest point', f"{row['Max_Distance_m']:.0f} m from an inlier"),
        ('Lens distortion', distortion),
    )
    for k, (name, value) in enumerate(facts):
        write(0, 3.45 + 0.24 * k, name, color='#666666')
        write(1.2, 3.45 + 0.24 * k, value)
    note = (
        '* Median offset of road features held out from the fit,\n'
        'over 20 locations. Not measured here; excludes the\n'
        'position error of the orthophoto itself.'
    )
    if distance_map.on_road:
        note += '\n\nPale colors: outside the lane polygons, not counted.'
    write(0, 4.45, note, 8, '#666666', va='top', linespacing=1.3)
    return figure


def find_replaced_image(registration: CachedRegistration, filepath: Path, ortho_filepath: Path) -> Path | None:
    """Return the orthophoto or master frame that no longer is the image the registration was computed from.

    Both are compared with the hashes in the cache, which are of the orthophoto's file and of the
    decoded master frame. The master frame is looked for next to the cache, and skipped if it is not there.
    """
    hashes = registration.info.get('hashes', {})
    if compute_file_hash(ortho_filepath) != hashes.get('ortho'):
        return ortho_filepath
    master_filepath = filepath.with_name(f'{registration.location_id}.png')
    master_frame = cv2.imread(str(master_filepath)) if master_filepath.is_file() else None
    if master_frame is not None and compute_hash(master_frame) != hashes.get('master'):
        return master_filepath
    return None


def report_location(
    filepath: Path, ortho_folder: Path, args: argparse.Namespace, config: dict, output_dir: Path, logger: logging.Logger
) -> dict | None:
    """Write one location's map and return its row of the summary table, or None when it cannot be reported on.

    A registration made with another orthophoto than the one in ``ortho_folder``, or with another
    master frame than the one next to it, is refused: it no longer describes the location. A cache
    without its master frame next to it is accepted.
    """
    registration = read_registration(filepath, logger)
    if registration is None:
        return None
    location_id = registration.location_id
    ortho_filepath = ortho_folder / f'{location_id}.png'
    geo_source = get_geo_params_source(args.geo_source, ortho_folder, location_id, logger)
    orthophoto = cv2.imread(str(ortho_filepath), cv2.IMREAD_GRAYSCALE)
    if orthophoto is None:
        logger.error(f"Could not read the orthophoto '{ortho_filepath}'; set its folder with --ortho-folder.")
        return None
    replaced = find_replaced_image(registration, filepath, ortho_filepath)
    if replaced is not None:
        logger.error(
            f"'{replaced}' has changed since '{filepath}' was computed; run 'geotrax georeference' again to renew it."
        )
        return None
    ortho_params = get_ortho_parameters(
        ortho_folder, location_id, geo_source, config['transformation']['cutout_width_px'], logger
    )
    segmentation = get_road_section_lane_geometry(ortho_folder, args.segmentation_folder, location_id, logger)

    distance_map = compute_distance_map(
        registration, orthophoto.shape[::-1], ortho_params, segmentation, config, logger
    )
    if distance_map is None:
        return None
    row = summarize(registration, distance_map, ortho_params, segmentation, config, logger)
    figure = draw_report(registration, distance_map, row, orthophoto)
    output_path = output_dir / f'{location_id}_accuracy.png'
    with atomic_output(output_path, keep_suffix=True) as tmp_path:
        figure.savefig(tmp_path, dpi=200)
    logger.info(f"Saved the accuracy report of location '{location_id}' to '{output_path}'.")
    warn_about_far_road(distance_map, location_id, config.get('coverage', {}), logger)
    return row


def warn_about_far_road(
    distance_map: DistanceMap, location_id: str, coverage_cfg: dict, logger: logging.Logger
) -> float:
    """Log the share of the visible road far from any inlier, and return it.

    The limits are those of the track coverage check, cfg -> georef -> coverage -> max_distance_m
    and warn_far_share; above the latter the line is a warning.
    """
    limit = coverage_cfg.get('max_distance_m', 25.0)
    share = float((distance_map.distance[distance_map.counted] > limit).mean())
    area = 'road' if distance_map.on_road else 'frame'
    message = (
        f"Location '{location_id}': {share:.1%} of the visible {area} is over {limit:g} m from the nearest inlier."
    )
    logger.log(logging.WARNING if share > coverage_cfg.get('warn_far_share', 0.1) else logging.INFO, message)
    return share


def report_accuracy(args: argparse.Namespace, logger: logging.Logger) -> None:
    """Report on every cached registration that *args.input* resolves to.

    A location that cannot be reported on, including one whose files make a shared helper exit or
    fail with an error, does not stop the others; the command then exits 1 at the end.
    """
    config = load_config(args.cfg, logger, args)
    sync_args_with_config(args, config, logger)
    validate_refinement_config(config['georef'], logger)
    files = find_registrations(args.input, logger)
    ortho_folder = args.ortho_folder or default_ortho_folder(files[0])
    output_dir = get_output_dir(files[0], config['output'])
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for filepath in files:
        try:
            row = report_location(filepath, ortho_folder, args, config['georef'], output_dir, logger)
        except SystemExit:
            row = None
        except Exception as e:
            logger.error(f"Could not report on '{filepath}': {type(e).__name__}: {e}")
            row = None
        if row is not None:
            rows.append(row)
    if rows:
        with atomic_output(output_dir / TABLE_NAME) as tmp_path:
            pd.DataFrame(rows).to_csv(tmp_path, index=False)
    failed = len(files) - len(rows)
    outcome = f'; {failed} failed.' if failed else '.'
    logger.notice(f"Reported on {len(rows)} of {len(files)} location(s) in '{output_dir}'{outcome}")
    if failed:
        sys.exit(1)


def _build_parser() -> tuple:
    """
    Build the accuracy parser and its ``dest -> CfgArg`` map.

    Split out of ``parse_cli_args`` so that the documentation site renders its CLI reference
    from the same parser the command uses (see docs/_scripts/gen_reference.py).
    """
    parser = argparse.ArgumentParser(
        description="Map how well each location's master frame is registered to its orthophoto"
    )
    parser.add_argument(
        'input',
        type=Path,
        help=f"A cached registration ('<location>{REGISTRATION_CACHE_SUFFIX}'), or a folder that holds them: the "
        "master frames folder, or the orthophoto folder with its 'master_frames' sub-folder.",
    )

    optional = parser.add_argument_group('Optional arguments')
    cfg_paths = {}
    add_cfg_arg(
        optional,
        '--ortho-folder',
        '-orf',
        type=Path,
        cfg='input.ortho_folder',
        paths=cfg_paths,
        coerce=Path,
        help='Folder with the orthophotos and their georeferencing files.',
        default_note='then the folder above the registrations',
    )
    add_cfg_arg(
        optional,
        '--segmentation-folder',
        '-osf',
        type=Path,
        cfg='input.segmentation_folder',
        paths=cfg_paths,
        coerce=Path,
        help='Folder with the lane segmentation files (.csv).',
        default_note="then '<ortho-folder>/segmentations'",
    )
    add_cfg_arg(
        optional,
        '--geo-source',
        '-gs',
        choices=['metadata-tif', 'text-file', 'center-text-file'],
        cfg='georef.processing.geo_source',
        paths=cfg_paths,
        help='Source of the georeferencing parameters.',
        default_note='then auto-detect',
    )
    cfg_paths |= add_common_args(optional)

    return parser, cfg_paths


def parse_cli_args(argv: list | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser, cfg_paths = _build_parser()
    return finalize_cli_args(parser, cfg_paths, argv)


def main() -> None:
    """Command-line entry point."""
    args = parse_cli_args()
    logger = setup_logger(__name__, args.verbose, args.log_path)

    report_accuracy(args, logger)


if __name__ == '__main__':
    main()
