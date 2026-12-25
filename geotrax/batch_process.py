#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""
batch_process.py - Primary Entry Point for the Full Geo-trax Pipeline

This is the go-to script for running Geo-trax. It orchestrates the complete pipeline —
detection/tracking/stabilization, georeferencing, visualization, and plotting — for a single
video file or an entire directory tree of videos. Key features:
- Smart skip-if-exists: each stage checks for its output before running; only missing results
  are (re-)computed, making re-runs fast and safe.
- Selective stage control: --viz-only, --geo-only, --no-geo, and --plot-only let you re-run
  or skip any subset of stages without touching the rest.
- Dry-run mode (--dry-run): prints exactly which files and stages would run — nothing is
  executed. Combine with --verbose for a full preview before committing to a long batch job.
- Batch-directory mode: recursively finds all videos under the input path, with optional
  exclusion of specific sub-folders (--folders-exclude) or filename patterns
  (--exclude-patterns). Note: --cut-frame-right is ignored in batch-directory mode (with a
  warning if it was passed) so that every video is always processed in full.

Usage:
  geotrax batch <input> [options]

Arguments:
  input : Path to a video file (.mp4, .mov, .avi, .mkv) or a directory of video files
          (searched recursively).

Batch Processing Options:
    --help, -h          : Show this help message and exit.
    --yes, -y           : Skip all overwrite confirmation prompts (use with --overwrite).
    --overwrite, -o     : Re-run stages whose output already exists and overwrite it.
    --dry-run, -dr      : Preview which files and stages would be processed without
                          executing anything. Add --verbose for full per-stage detail.
    --viz-only, -vo     : Skip detection, tracking, stabilization, and georeferencing;
                          only (re-)run visualization. Requires existing .txt tracking results.
    --geo-only, -go     : Skip detection, tracking, and stabilization; only (re-)run
                          georeferencing. Requires existing .txt tracking results.
    --plot-only, -po    : Skip all pipeline stages; only (re-)generate plots from existing
                          results.
    --no-geo, -ng       : Skip georeferencing; run detection/tracking/stabilization and
                          visualization only (pixel-coordinate output).
    --folders-exclude, -fe <str> [<str> ...] : Sub-folder names to skip when scanning for
                          videos; a matching folder is skipped together with everything nested
                          below it. Defaults to cfg -> batch -> folders_exclude (['results']).
    --exclude-patterns, -ep <str> [<str> ...] : Skip videos whose filename contains any of
                          these substrings (e.g., --exclude-patterns test temp).
                          Defaults to cfg -> batch -> exclude_patterns.

Shared Options:
    --cfg, -c <path>    : Path to a custom pipeline config file. Defaults to the bundled config;
                          run 'geotrax config show' to view it or 'geotrax config copy' to customize.
    --set, -st <KEY=VALUE>       : Override a pipeline config value for this run; repeat for more
                          than one, e.g. --set conf=0.35 --set iou=0.6. KEY is a dotted path or any
                          unambiguous tail of one; VALUE uses YAML rules. Prefer the dedicated flag
                          where one exists; passing both for the same key is an error.
    --output-folder, -of <str> : Root folder for pipeline outputs (bare name or absolute path).
                          A bare name creates a sub-folder next to each input video; an absolute
                          path is shared across all inputs in the batch. Also sets the base for
                          plots/. Defaults to cfg -> output -> folder (historical default: 'results').
    --log-path, -lp <str> : Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.
    --verbose, -v       : Also show INFO messages on the console (default: warnings and key notices only).

Processing Options:
    --model, -m <str>     : Detection model to use — a local file path OR an
                          'hf://<org>/<repo>/<path/to/file>.pt' Hugging Face reference (auto-downloaded and
                          cached). Defaults to cfg -> extraction -> model.
    --class-names, -cn <ID=NAME|FILE> [...] : Rename class-id -> name labels with a .yaml/.json mapping
                          file or inline ID=NAME pairs (e.g. -cn 0=car 1=bus). Defaults to
                          cfg -> extraction -> class_rename, then the model's own names, then integer IDs.
    --conf, -co <float>   : Detection confidence threshold. Defaults to cfg -> ultralytics -> conf.
    --classes, -cls <int> [<int> ...] : Vehicle class IDs to extract (e.g., --classes 0 1 2).
                          Defaults to cfg -> ultralytics -> classes.
    --cut-frame-left, -cfl <int> : Skip the first N frames. Defaults to cfg -> processing -> cut_frame_left.
    --cut-frame-right, -cfr <int> : Stop at this frame number. Applies to single-file input only;
                          ignored in batch-directory mode, which warns and processes every video
                          in full. Defaults to cfg -> processing -> cut_frame_right.
    --interpolate / --no-interpolate : Fill per-track frame gaps with linear interpolation; adds
                          an is_interpolated column to the .txt output (0 = detected, 1 = synthetic).
                          Defaults to cfg -> extraction -> interpolate (default: false).
    --tile [<int> [<int>]] / --no-tile : Detect on overlapping windows of the frame (Ultralytics native
                          tiling), for vehicles smaller than the model was trained on: '--tile H W' sets the
                          window size in source pixels (default model: about 210 m of ground wide, e.g.
                          --tile 1080 1920 for 4K from about 300 m), '--tile S' a square window, and a bare
                          '--tile' uses cfg -> ultralytics -> imgsz. Windows overlap by
                          cfg -> ultralytics -> tile_overlap. Defaults to cfg -> ultralytics -> tile.
    --stab-gpu / --no-stab-gpu, -sg : CUDA-accelerate stabilization (requires a CUDA-enabled OpenCV
                          build; no CPU fallback). Defaults to cfg -> stabilo -> gpu.
    --stab-gpu-device-id, -sgid <int> : CUDA device index used when stabilization GPU is enabled.
                          Defaults to cfg -> stabilo -> gpu_device_id.
    --stab-detector, -sdet <str> : Stabilization feature detector: classical (orb, sift, rsift, brisk, kaze,
                          akaze) or learning-based (xfeat, disk, dedode, keynet, loftr).
                          Defaults to cfg -> stabilo -> detector_name.
    --stab-device, -sdev <str> : Torch device for the learning-based detectors/matchers (auto, cpu, cuda,
                          mps); ignored by the classical detectors. Defaults to cfg -> stabilo -> device.
    For full detection and tracking control (model, IoU, image size, tracker settings, etc.),
    use --set (e.g. --set iou=0.6) or edit cfg -> ultralytics and cfg -> tracker in the
    pipeline config (run 'geotrax config copy').

Georeferencing Options:
    --ortho-folder, -orf <path>    : Path to the folder with orthophotos (.png, .tif, .txt).
                          Defaults to cfg -> input -> ortho_folder, then 'ORTHOPHOTOS' at the
                          same level as 'PROCESSED' in input.
    --geo-source, -gs <choice>     : Georeferencing parameter source: metadata-tif, text-file, or
                          center-text-file. Auto-detected if omitted.
                          Defaults to cfg -> georef -> processing -> geo_source.
    --ref-frame, -rf <int>         : Reference frame number; must match the value used for stabilization
                          (--cut-frame-left), which is adopted automatically when this flag is
                          omitted. Defaults to cfg -> georef -> processing -> ref_frame.
    --no-master, -nm               : Disable the master-frame approach regardless of config.
                          When not set, cfg -> georef -> processing -> use_master applies.
    --master-folder, -mf <path>    : Path to the folder containing master frame files (.png).
                          Defaults to cfg -> input -> master_folder, then '<ortho-folder>/master_frames'.
    --recompute, -r                : Force recomputation of the master→orthophoto homography
                          even if a cached result exists.
                          Defaults to cfg -> georef -> processing -> recompute.
    --segmentation-folder, -osf <path> : Path to the folder with road segmentation CSV files
                          (used for lane assignment during georeferencing) and, when
                          --plot-segmentations is enabled, the corresponding overlay PNG files
                          used as plot backgrounds. Defaults to cfg -> input -> segmentation_folder,
                          then '<ortho-folder>/segmentations'.
    --geo-gpu / --no-geo-gpu, -gg  : CUDA-accelerate georeferencing image registration (requires
                          cfg -> georef -> matching -> detector_name: orb AND a CUDA-enabled OpenCV
                          build; no CPU fallback). Defaults to cfg -> georef -> matching -> gpu.
    --geo-gpu-device-id, -ggid <int> : CUDA device index used when georeferencing GPU is enabled.
                          Defaults to cfg -> georef -> matching -> gpu_device_id.
    --geo-detector, -gdet <str> : Registration detector: classical (orb, sift, rsift, brisk, kaze, akaze)
                          or learning-based (xfeat, disk, dedode, keynet, loftr).
                          Defaults to cfg -> georef -> matching -> detector_name.
    --geo-device, -gdev <str> : Torch device for the learning-based detectors/matchers (auto, cpu, cuda,
                          mps); ignored by the classical detectors. Defaults to cfg -> georef -> matching -> device.
    --geo-refine / --no-geo-refine : Refine each registration by guided matching over the whole frame.
                          Defaults to cfg -> georef -> refinement -> enabled.
    --geo-distortion <choice>      : Lens distortion of the drone camera in the refined registration: none,
                          estimate, or auto. Defaults to cfg -> georef -> distortion -> mode.

Visualization Options:
    --save / --no-save, -s  : Save the annotated output video to file.
                          Defaults to cfg -> visualization -> save.
    --show / --no-show, -sh : Open a live preview window during processing.
                          Defaults to cfg -> visualization -> show.
    --viz-mode, -vm <int> [<int> ...] : Annotation source frame(s): 0=original, 1=stabilized,
                          2=reference frame, 3=rotated boxes on the original frame,
                          4=rotated boxes on the stabilized frame (3 and 4 rotate each box to
                          the per-frame heading; both require stabilization). Accepts multiple
                          values (e.g. 0 1 4) to render one video per mode. Defaults to cfg ->
                          visualization -> viz_mode.
    --plot-trajectories, -pt : Overlay all trajectory positions on the first frame before the
                          main annotation pass. Defaults to cfg -> visualization -> plot_trajectories.
    --plot-delay, -pd <int> : Frames to hold the trajectory overlay; only relevant with
                          --plot-trajectories. Defaults to cfg -> visualization -> plot_delay.
    --show-conf, -sc    : Include detection confidence score in bounding-box labels.
                          Defaults to cfg -> visualization -> show_conf.
    --show-lanes, -sl   : Include lane ID in bounding-box labels (requires georeferencing).
                          Defaults to cfg -> visualization -> show_lanes.
    --show-class-names, -scn : Include vehicle class name in bounding-box labels.
                          Defaults to cfg -> visualization -> show_class_names.
    --hide-labels, -hl  : Suppress all text label overlays.
                          Defaults to cfg -> visualization -> hide_labels.
    --hide-tracks, -ht  : Suppress track tail lines.
                          Defaults to cfg -> visualization -> hide_tracks.
    --hide-speed, -hs   : Suppress speed values in labels (requires georeferencing).
                          Defaults to cfg -> visualization -> hide_speed.
    --speed-unit, -su <choice> : Speed display unit: km/h or mi/h.
                          Defaults to cfg -> visualization -> speed_unit.
    --speed-deadzone, -sdz <float> : Floor displayed speeds <= this value (in the chosen speed unit) to 0; 0 disables.
                          Defaults to cfg -> visualization -> speed_deadzone.
    --class-filter, -cf <int> [<int> ...] : Vehicle class IDs to exclude from visualization
                          (e.g., -cf 1 2 hides buses and trucks).
                          Defaults to cfg -> visualization -> class_filter.
    --tail-length, -tl <int> : Number of past positions drawn as a fading track trail [frames]; [1, inf).
                          Defaults to cfg -> visualization -> tail_length.
    --line-width, -lw <int> : Bounding-box and track stroke width [px]; [1, inf).
                          Defaults to cfg -> visualization -> line_width.
    --heading-smoothing, -hsm <int> : Smoothing window [frames] of the heading in modes 3 and 4.
                          Defaults to cfg -> visualization -> heading_smoothing.
    --heading-min-speed, -hms <float> : Speed [px/frame] below which modes 3 and 4 keep the last heading.
                          Defaults to cfg -> visualization -> heading_min_speed.
    --edge-clip-margin, -ecm <float> : Distance [px] from a frame edge within which modes 3 and 4 clip
                          the rotated box to its visible part.
                          Defaults to cfg -> visualization -> edge_clip_margin.
    --edge-clip-smoothing, -ecs <float> : Smoothing window [frames] of that clipping; 0 disables it.
                          Defaults to cfg -> visualization -> edge_clip_smoothing.

Plotting Options:
    --plot-save / --no-plot-save, -ps  : Save plots as PDF files.
                          Defaults to cfg -> plotting -> save.
    --plot-show / --no-plot-show, -psh : Show plots interactively.
                          Defaults to cfg -> plotting -> show.
    --plot-aggregate, -pa : When the input is a folder, merge trajectories from all videos
                          sharing the same location ID into one combined plot per location.
                          Defaults to cfg -> plotting -> aggregate.
    --plot-points, -pp  : Plot discrete trajectory points instead of connected lines.
                          Defaults to cfg -> plotting -> plot_points.
    --plot-segmentations, -pseg : Produce an additional trajectory plot overlaid on the lane
                          segmentation overlay PNG (pre-generate with tools/viz_segmentations.py).
                          Defaults to cfg -> plotting -> use_segmentations.
    --plot-class-filter, -pcf <int> [<int> ...] : Vehicle class IDs to exclude from plots
                          (e.g., -pcf 1 2 excludes buses and trucks).
                          Defaults to cfg -> plotting -> class_filter.

Examples:
  1. Full pipeline on a single video — detect, track, stabilize, georeference, save annotated video with lane
     IDs, and generate plots:
        geotrax batch data/video.mp4 --show-lanes

  2. Pixel-coordinate only (no georeferencing) — detect, track, stabilize, save annotated
     video with class names and confidence scores, and generate plots:
        geotrax batch data/U_video_cut.mp4 --no-geo --show-class-names --show-conf

  3. Dry-run on a directory to preview what would be processed without executing anything:
        geotrax batch path/to/PROCESSED/ --dry-run --verbose

  4. Re-run visualization only (existing .txt results) — save with lane IDs, stabilized view:
        geotrax batch data/video.mp4 --viz-only --save --show-lanes --viz-mode 1

  5. Re-run georeferencing only with a forced homography recompute:
        geotrax batch data/video.mp4 --geo-only -orf path/to/orthophotos --recompute

  6. Batch-process a directory, overwrite all existing results without prompts, save videos:
        geotrax batch path/to/PROCESSED/ --overwrite --yes

  7. Generate aggregated trajectory plots only from existing results, excluding buses and trucks:
        geotrax batch path/to/PROCESSED/ --plot-only --plot-aggregate \
            --plot-class-filter 1 2

  8. Use a lenient detection preset and skip videos matching 'test' or 'tmp' in their name:
        geotrax batch path/to/videos/ -c geotrax/cfg/lenient.yaml \
            --exclude-patterns test tmp --no-geo

Notes:
  - Skip-if-exists: each stage is skipped, with a warning, if its output file already exists. Use
    --overwrite (with optional --yes) to force re-execution of any stage. Of several --viz-mode
    videos, only the missing ones are rendered.
  - Stage dependencies: georeferencing and visualization both require .txt tracking results.
    A video in which nothing was detected has none; it is recorded as such and counts as done,
    not failed. A video that was never extracted fails --geo-only and --viz-only.
  - --cut-frame-right is reset to null in batch-directory mode; all videos are always
    processed through to their last frame.
  - --dry-run does not create the log file; use it freely before committing to a long run.
  - For full detection, tracking, and stabilization control (model, IoU, image size, tracker
    algorithm via cfg -> tracker -> active, stabilizer settings), edit the pipeline config;
    run 'geotrax config copy' to get an editable local copy.
"""

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

from tqdm import tqdm

from geotrax.extract import add_processing_args, detect_track_stabilize
from geotrax.georeference import add_georeferencing_args, georeference, protect_other_files
from geotrax.plot import add_plotting_args, default_plot_args, generate_plots
from geotrax.utils.cli_utils import add_cfg_arg, add_common_args, finalize_cli_args
from geotrax.utils.config_utils import load_config, sync_args_with_config
from geotrax.utils.constants import VIDEO_FORMATS
from geotrax.utils.file_utils import (
    DEFAULT_OUTPUT,
    check_if_results_exist,
    determine_suffix_and_fourcc,
    is_sidecar_file,
    no_vehicles_detected,
    output_folder_exclusion,
)
from geotrax.utils.logging_utils import BColors, setup_logger
from geotrax.visualize import add_visualization_args, resolve_viz_modes, visualize_results

# Stage labels: used both as display text and as the dispatch key in should_process_file
ACTION_EXTRACT = "Detecting, tracking, and stabilizing"
ACTION_GEOREF = "Georeferencing"
ACTION_VISUALIZE = "Visualizing"


class MissingInputError(Exception):
    """A requested stage cannot run because the video was never extracted; the video counts as failed."""


def process_input(args: argparse.Namespace, logger: logging.Logger) -> None:
    """
    Process the input file or directory.

    Videos that could not be processed are collected rather than aborting the run, and reported
    together at the end; the command then exits non-zero so a failure inside a long unattended
    batch is still visible to a caller that only inspects the exit status.
    """
    input_path = args.input
    if not input_path.exists():
        logger.critical(f"File or directory '{input_path}' not found.")
        sys.exit(1)
    if input_path.is_file() and input_path.suffix.lower() not in VIDEO_FORMATS:
        logger.critical(f"'{input_path}' is not a video file ({', '.join(sorted(VIDEO_FORMATS))}) or a folder.")
        sys.exit(1)

    # Each stage re-runs this reconciliation on its own config load; doing it here too gives the
    # orchestrator itself (directory scan, output paths) the same effective values.
    full_cfg = load_config(args.cfg, logger, args)
    sync_args_with_config(args, full_cfg, logger)
    out_cfg = full_cfg.get('output', DEFAULT_OUTPUT)

    # A config may set batch.folders_exclude to null; normalize before appending to it.
    args.folders_exclude = list(args.folders_exclude or [])

    # Every artifact — including the annotated '<stem>_mode_<N>.mp4' videos, which match
    # VIDEO_FORMATS — is written to cfg -> output -> folder. That folder is configurable, but
    # batch.folders_exclude defaults to the literal ['results'], so with a custom output folder
    # the recursive scan re-ingested its own annotated videos as inputs on the next run. Derive
    # the exclusion from the configured folder instead of relying on the two happening to match.
    # A relative folder is excluded by name, an absolute one by path (see output_folder_exclusion).
    output_folder_name, output_dir = output_folder_exclusion(out_cfg)
    if output_dir is not None:
        logger.info(f"Excluding the configured output folder '{output_dir}' from the video scan.")
    elif output_folder_name and output_folder_name not in args.folders_exclude:
        args.folders_exclude.append(output_folder_name)
        logger.info(f"Excluding the configured output folder '{output_folder_name}' from the video scan.")

    failed, plotting_failed, interrupted = [], False, False
    try:
        if input_path.is_file():
            if not process_file(input_path, args, logger, out_cfg):
                failed.append(input_path)
        elif input_path.is_dir():
            logger.notice(f"Batch processing all videos in: '{input_path}'")
            if args.cut_frame_right is not None and 'cut_frame_right' in getattr(args, '_cli_provided', ()):
                logger.warning(
                    f"Ignoring --cut-frame-right {args.cut_frame_right}: in batch-directory mode "
                    "every video is processed through to its last frame."
                )
            args.cut_frame_right = None
            args._cfg_pinned = {'cut_frame_right'}
            resolved_input = input_path.resolve()
            inside_output = output_dir is not None and resolved_input.is_relative_to(output_dir)
            if resolved_input.name in args.folders_exclude or inside_output:
                logger.warning(
                    f"'{input_path}' is itself an excluded folder (cfg -> batch -> folders_exclude or the "
                    "configured output folder), so none of the videos in it will be processed."
                )
            potential_files_to_process = [file for file in input_path.rglob('*') if file.is_file() and file.suffix.lower() in VIDEO_FORMATS]
            files_to_process = filter_files_to_process(potential_files_to_process, args, logger, input_path, output_dir)
            files_to_process = sorted(files_to_process)

            pbar = tqdm(files_to_process, unit="video")
            for file in files_to_process:
                pbar.set_description(f"Processing: '{file}'")
                if not process_file(file, args, logger, out_cfg):
                    failed.append(file)
                pbar.update(1)
            pbar.close()

            plotting_enabled = args.plot_save is not False or args.plot_show is not False
            if plotting_enabled and not args.viz_only and not args.geo_only:
                try:
                    run_plotting(input_path, args, logger, files_to_process)
                except (Exception, SystemExit) as e:
                    logger.error(f"Plotting failed for '{input_path}': {e!r}")
                    plotting_failed = True
    except KeyboardInterrupt:
        logger.error("Batch processing interrupted by user.")
        interrupted = True

    if failed:
        listed = '\n  '.join(str(file) for file in failed)
        logger.error(f"{len(failed)} video(s) could not be processed:\n  {listed}")
    if interrupted:
        sys.exit(130)
    if failed or plotting_failed:
        sys.exit(1)


def run_plotting(path: Path, args: argparse.Namespace, logger: logging.Logger, videos: list | None = None) -> None:
    """
    Run the plotting function for the given path.

    For a directory, ``videos`` are the videos of this run, in nested folders too: plotting on its own
    looks only at the files lying directly in a directory.
    """
    logger.info(f"Generating plots for: '{path}'")
    if not args.dry_run:
        plot_args = default_plot_args(
            input=path,
            videos=videos,
            save=args.plot_save,
            show=args.plot_show,
            cfg=args.cfg,
            set=args.set,  # --set overrides must reach the plotting stage too
            output_folder=args.output_folder,
            log_path=args.log_path,
            verbose=args.verbose,
            aggregate=args.plot_aggregate,
            ortho_folder=args.ortho_folder,
            segmentation_folder=args.segmentation_folder,
            segmentations=args.plot_segmentations,
            points=args.plot_points,
            class_filter=args.plot_class_filter,
            model=getattr(args, 'model', None),
            class_names=getattr(args, 'class_names', None),
        )
        generate_plots(plot_args, logger)


def process_file(file: Path, args: argparse.Namespace, logger: logging.Logger, out_cfg: dict = None) -> bool:
    """
    Process the file if it is a video file and not in the results directory.

    Returns True when every requested stage ran, False when the video was abandoned. This is the
    only isolation between videos in a directory run, so SystemExit is caught alongside Exception:
    the stage functions signal an unrecoverable per-video condition (an unreadable video, a
    missing master frame) by logging and calling sys.exit(1) rather than by raising, and
    SystemExit derives from BaseException, so it would otherwise pass straight through here and
    through the KeyboardInterrupt handler in process_input, abandoning every remaining video and
    the final plotting pass. A genuine Ctrl+C still propagates.

    When georeferencing is requested, its output paths are checked before the first stage, so that a
    video whose results would overwrite its flight log or its tracks fails before the long extraction,
    not after.

    Georeferencing may replace ``args.ref_frame`` with the frame recorded for this video; it gets its
    requested value back at the end, since the same args serve every later video.
    """
    requested_ref_frame = getattr(args, 'ref_frame', None)
    try:
        logger.info(f"Processing: '{file}'")
        if not args.viz_only and not args.no_geo and not args.plot_only:
            protect_other_files(file, out_cfg, logger)

        if not args.viz_only and not args.geo_only and not args.plot_only:
            process_step(file, args, logger, ACTION_EXTRACT, detect_track_stabilize, out_cfg)

        if not args.viz_only and not args.no_geo and not args.plot_only:
            process_step(file, args, logger, ACTION_GEOREF, georeference, out_cfg)

        if (args.save is not False or args.show is not False) and not args.plot_only and not args.geo_only:
            process_step(file, args, logger, ACTION_VISUALIZE, partial(visualize_missing_modes, out_cfg=out_cfg), out_cfg)

        if (args.plot_save is not False or args.plot_show is not False) and not args.viz_only and not args.geo_only and not args.input.is_dir():
            if no_vehicles_detected(file, out_cfg):
                logger.info(f"'{file}' - No vehicles were detected. Skipping plotting.")
            else:
                run_plotting(file, args, logger)

    except SystemExit:
        logger.error(f"Error with {file}: a pipeline stage stopped the run (see the error above).")
        return False
    except Exception as e:
        logger.error(f"Error with {file}: {e}")
        return False
    finally:
        args.ref_frame = requested_ref_frame

    return True


def process_step(file: Path, args: argparse.Namespace, logger: logging.Logger, action: str, func, out_cfg: dict = None) -> None:
    """
    Process a specific step (processing, georeferencing, visualizing) for the file.
    """
    if should_process_file(file, args, logger, action, out_cfg):
        logger.info(f"{action}: '{file}'")
        if not args.dry_run:
            args.source = file
            func(args, logger)


def missing_viz_modes(file: Path, args: argparse.Namespace, logger: logging.Logger, out_cfg: dict = None) -> list:
    """
    Return the requested visualization modes without an annotated video.

    With --no-save, that is all of them: a preview alone neither replaces nor needs a saved video.
    """
    viz_modes = resolve_viz_modes(args, logger)
    if args.save is False:
        return viz_modes
    suffix = determine_suffix_and_fourcc()[0]
    return [mode for mode in viz_modes if not check_if_results_exist(file, "visualized", mode, suffix, output_cfg=out_cfg)[0]]


def visualize_missing_modes(args: argparse.Namespace, logger: logging.Logger, out_cfg: dict = None) -> None:
    """
    Visualize a video in the requested modes, or without --overwrite only in those not rendered yet.

    ``args.viz_mode`` gets its requested value back, since the same args serve every later video.
    """
    requested_modes = args.viz_mode
    if not args.overwrite:
        viz_modes, missing = resolve_viz_modes(args, logger), missing_viz_modes(args.source, args, logger, out_cfg)
        if len(missing) < len(viz_modes):
            logger.warning(
                f"'{args.source}' - Keeping the existing annotated video of mode {', '.join(str(m) for m in viz_modes if m not in missing)} "
                f"(overwrite not allowed) and rendering mode {', '.join(map(str, missing))}."
            )
        args.viz_mode = missing
    try:
        visualize_results(args, logger)
    finally:
        args.viz_mode = requested_modes


def filter_files_to_process(
    files: list, args: argparse.Namespace, logger: logging.Logger, root: Path = None, output_dir: Path = None
) -> list:
    """
    Filter files based on exclusion criteria (folders and patterns).

    An excluded folder is excluded together with everything beneath it, so every directory
    component of the path is tested rather than only the immediate parent, which let
    '<excluded>/<subdir>/video.mp4' through on a recursive scan. Components are taken relative to
    *root* when given, so that a directory name above the scanned tree cannot match by accident.
    The name of *root* itself is still tested: pointing batch straight at an output folder
    ('geotrax batch D1/results/') would otherwise ingest the annotated '<stem>_mode_<N>.mp4'
    videos lying directly inside it as new inputs. It is resolved first, since the name of '.' is
    empty. *output_dir* is an absolute, shared output folder; it is matched by resolved path
    rather than by name, so only that one directory is skipped. The '._*' files that macOS writes
    next to the videos on some drives are left out as well.
    """
    excluded_folders = set(args.folders_exclude or [])
    root_name = (root.resolve().name,) if root else ()
    filtered_files = []
    for file in files:
        if is_sidecar_file(file):
            continue
        try:
            scanned_parts = root_name + file.relative_to(root).parent.parts if root else file.parent.parts
        except ValueError:
            scanned_parts = file.parent.parts

        if excluded_folders.intersection(scanned_parts) or (output_dir and file.resolve().is_relative_to(output_dir)):
            logger.info(f"Skipping '{file}' as it's in an excluded folder.")
            continue

        if args.exclude_patterns and any(pattern in file.name for pattern in args.exclude_patterns):
            logger.info(f"Skipping '{file}' due to matching exclusion pattern.")
            continue

        filtered_files.append(file)

    return filtered_files


def should_process_file(file: Path, args: argparse.Namespace, logger: logging.Logger, action: str, out_cfg: dict = None) -> bool:
    """
    Determine if the video should be processed, georeferenced, or visualized based on the existing results and user input.

    A video in which extraction found no vehicles has no tracks file, but its run metadata records
    that (no_vehicles_detected): its extraction counts as done, and its later stages are skipped as
    having nothing to do, so the video is not a failure. A missing tracks file without that record
    means the video was never extracted. In a --dry-run that includes extraction, the later stages
    would run after it; otherwise, as with --geo-only or --viz-only, the requested stage cannot run,
    and MissingInputError marks the video as failed, so the batch exits with status 1.
    """
    txt_exists = check_if_results_exist(file, "processed", output_cfg=out_cfg)[0]
    nothing_detected = not txt_exists and no_vehicles_detected(file, out_cfg)
    processing_steps = "detection, tracking, and stabilization"

    if action == ACTION_EXTRACT:
        if nothing_detected and not args.overwrite:
            logger.warning(f"'{file}' - An earlier extraction detected no vehicles; skipping it (pass --overwrite to rerun).")
            return False
        return handle_existing_results(file, args, logger, txt_exists or nothing_detected, processing_steps)
    if action not in (ACTION_GEOREF, ACTION_VISUALIZE):
        return False
    if nothing_detected:
        logger.info(f"'{file}' - No vehicles were detected. Skipping {action.lower()}.")
        return False
    if not txt_exists:
        if args.dry_run and not (args.geo_only or args.viz_only):
            return True
        raise MissingInputError(f"no {processing_steps} results found, so {action.lower()} cannot run; extract the video first.")
    if action == ACTION_GEOREF:
        csv_exists = check_if_results_exist(file, "georeferenced", output_cfg=out_cfg)[0]
        return handle_existing_results(file, args, logger, csv_exists, action)
    # Results count as present only if every mode the visualizer will render exists
    return handle_existing_results(file, args, logger, not missing_viz_modes(file, args, logger, out_cfg), action)


def handle_existing_results(file: Path, args: argparse.Namespace, logger: logging.Logger, exists: bool, action: str) -> bool:
    """
    Handle existing results based on user input and overwrite options.

    A --dry-run overwrites nothing, so it lists the stage without asking.
    """
    if exists and not args.overwrite:
        logger.warning(f"'{file}' - {action} results already exist and overwrite not allowed.")
        return False
    elif exists and args.overwrite and not args.yes and not args.dry_run:
        user_input = input(f"{BColors.BOLD}Overwrite {action} results for: '{file}'? [y/n]: {BColors.ENDC}").lower()
        return user_input == 'y'
    return True


def _build_parser() -> tuple:
    """
    Build the batch parser and its ``dest -> CfgArg`` map.

    Split out of ``parse_cli_args`` so that the documentation site renders its CLI reference
    from the same parser the command uses (see docs/_scripts/gen_reference.py).
    """
    parser = argparse.ArgumentParser(description='Primary entry point for the full Geo-trax pipeline. Runs detection/tracking/stabilization, georeferencing, visualization, and plotting for a single video file or an entire directory tree. Stages are skipped if their output already exists; use --overwrite to force re-execution.')

    parser.add_argument('input', type=Path, help='Path to a video file or a directory of video files (searched recursively).')

    batch = parser.add_argument_group('Batch processing options')
    batch.add_argument('--yes', '-y', action='store_true', help='Automatically confirm prompts without waiting for user input')
    batch.add_argument('--overwrite', '-o', action='store_true', help='Overwrite existing files that have already been processed')
    batch.add_argument('--dry-run', '-dr', action='store_true', help='Preview which files and stages would be processed without executing anything. Add --verbose for full per-stage detail.')
    batch.add_argument('--viz-only', '-vo', action='store_true', help='Skip detection, tracking, stabilization, and georeferencing; only (re-)run visualization. Requires existing .txt tracking results.')
    batch.add_argument('--geo-only', '-go', action='store_true', help='Only run georeferencing; skip detection, tracking, and stabilization')
    batch.add_argument('--plot-only', '-po', action='store_true', help='Only generate plots; skip processing, georeferencing, and visualization')
    batch.add_argument('--no-geo', '-ng', action='store_true', help='Do not georeference the tracking data')
    cfg_paths = {}
    add_cfg_arg(batch, "--folders-exclude", "-fe", type=str, nargs='+', cfg='batch.folders_exclude', paths=cfg_paths,
                help="Folders to exclude from the batch processing, together with everything below them.")
    add_cfg_arg(batch, "--exclude-patterns", "-ep", type=str, nargs='+', cfg='batch.exclude_patterns', paths=cfg_paths,
                help="File name patterns to exclude (e.g., --exclude-patterns car_test drone_2023).")

    shared = parser.add_argument_group('Shared options')
    cfg_paths |= add_common_args(shared)

    processing = parser.add_argument_group('Processing options',
        'For full detection and tracking control (model, IoU, image size, tracker settings, etc.), '
        "use --set (e.g. --set iou=0.6) or edit cfg -> ultralytics and cfg -> tracker in the "
        "pipeline config (run 'geotrax config copy').")
    cfg_paths |= add_processing_args(processing)

    georef = parser.add_argument_group('Georeferencing options')
    cfg_paths |= add_georeferencing_args(georef)

    viz = parser.add_argument_group('Visualization options')
    cfg_paths |= add_visualization_args(viz, include_frame_range=False)  # cut-frame args come from the processing group above

    plotting = parser.add_argument_group('Plotting options')
    cfg_paths |= add_plotting_args(plotting, dest_prefix='plot_')  # plot_* dests so they don't clash with the visualization args

    return parser, cfg_paths


def parse_cli_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Each --*-only flag switches off the stages that the others select, and --no-geo the one stage
    that --geo-only leaves, so such a combination would run nothing; it is reported as a usage error.
    """
    parser, cfg_paths = _build_parser()
    args = finalize_cli_args(parser, cfg_paths)
    only = [flag for flag in ('--viz-only', '--geo-only', '--plot-only') if getattr(args, flag[2:].replace('-', '_'))]
    if len(only) > 1:
        parser.error(f"{' and '.join(only)} cannot be combined: each skips the stages the other runs.")
    if args.geo_only and args.no_geo:
        parser.error('--geo-only and --no-geo cannot be combined: together they leave no stage to run.')
    return args


def main() -> None:
    """
    Main function to process the input file or directory.
    """
    args = parse_cli_args()
    logger = setup_logger(__name__, args.verbose, args.log_path, args.dry_run)

    process_input(args, logger)


if __name__ == '__main__':
    main()
