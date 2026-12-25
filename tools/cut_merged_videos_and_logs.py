#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""
cut_merged_videos_and_logs.py - Merged Video and Flight Log Cutting Tool

Recursively searches a directory for video files whose stem contains a
configurable keyword (default: 'merged') and cuts them according to a cut
specification file with the same stem (e.g. '0_merged.mp4' → '0_merged.txt').
A DJI SRT flight log with the same stem ('0_merged.srt') is optional: when
present it is parsed and the relevant frames saved as a CSV alongside the cut
video; when absent only the video is cut. All companion files must reside in the
same directory as the merged video.

Prior to this tool, raw per-flight videos and their DJI SRT flight logs are
merged per session using tools/merge_videos_and_logs.py. DJI drones automatically
split continuous recordings into multiple files (typically capped at ~4 GB to
stay within FAT32 file-system limits), so a single hover session may span
several .mp4/.srt file pairs. merge_videos_and_logs.py concatenates the video
files into one merged .mp4 and concatenates the SRT files into one merged .srt.

The cutting points are defined by the user in a cut specification file (one cut
per line) — either by manually inspecting the merged video or with an automated
scene-change detector. Cut start frames are snapped to the nearest I-frame to
avoid re-encoding. Output filenames are derived automatically from an optional
location map (nearest named point to the GPS centroid of each clip) and a
per-label sequential counter (e.g. A1.mp4/A1.csv, A2.mp4/A2.csv, ...); the
location map auto-labels the outputs but does not determine the cutting itself.

This tool was developed for the Songdo Traffic dataset accompanying:
  Fonod et al., "Advanced computer vision for extracting georeferenced vehicle
  trajectories from drone imagery," Transportation Research Part C, 2025.
  https://doi.org/10.1016/j.trc.2025.105205

Usage:
  python tools/cut_merged_videos_and_logs.py <data_dir> [options]

Arguments:
  data_dir : Root directory to search recursively for merged video files.

Options:
  -h, --help                 : Show this help message and exit.
  -lm, --location-map <path> : Path to a JSON file mapping location labels to [lat, lon].
                               If omitted, all cuts are labeled 'unknown'.
  -nf, --name-filter <str>   : Keyword in the video filename used to identify merged sessions
                               (default: 'merged'). Case-insensitive substring match.
  -jm, --jump-ms <float>     : Report a step of the drone clock between two consecutive logged
                               frames below 0 or above this many milliseconds as a clock jump
                               (default: 100).
  --cleanup                  : Delete the merged source files (video + SRT flight log) of every
                               session whose cuts all succeeded; prompts for confirmation before
                               deleting (default: off).
  -dr, --dry-run             : Simulate the full pipeline without writing any files or running
                               ffmpeg; logs all actions that would be taken (default: off).
  -d, --debug                : Verbose ffmpeg output and OpenCV frame-level verification (default: off).
  -lp, --log-path <str>      : Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.
  -q, --quiet                : Reduce console verbosity to important messages only (default: show INFO-level detail).

Examples:
1. Cut all merged videos found under a PROCESSED directory:
   python tools/cut_merged_videos_and_logs.py /path/to/PROCESSED

2. Cut with a location map and delete merged files after processing:
   python tools/cut_merged_videos_and_logs.py /path/to/PROCESSED --location-map /path/to/locations.json --cleanup

3. Songdo dataset (see paper above), single session with intersection labels:
   python tools/cut_merged_videos_and_logs.py /path/to/PROCESSED/2022-10-04/D1/AM1 \\
     --location-map /path/to/songdo_intersections.json

4. Custom name filter (e.g. files named 'combined_flight.mp4'):
   python tools/cut_merged_videos_and_logs.py /path/to/PROCESSED --name-filter combined

Input:
- Video files (any format: .mp4, .mov, .avi, .mkv) whose stem contains the
  name filter keyword (case-insensitive, default: 'merged'), e.g. '0_merged.mp4'.
- For each matched video, the script looks for companion files with the exact
  same stem in the same directory:
    <stem>.txt : Cut specification file (required), one cut per line:
                    cut_start_frame, cut_end_frame[, rotation]
                  where:
                    cut_start_frame : 1-indexed frame where the cut starts.
                    cut_end_frame   : 1-indexed frame before which the cut ends, so
                                     '1, 100' gives frames 1 to 99; use -1 for the last
                                     frame of the merged video, which is left out as well.
                    rotation        : Optional CCW rotation in degrees (0, ±90, ±180, ±270).
                  Note: cut_start_frame may be adjusted forward to the nearest
                  I-frame to avoid re-encoding. A cut without an I-frame between its
                  start and its end is reported and left out.
    <stem>.srt : DJI SRT flight log (optional). If absent, the video is still
                 cut but no CSV flight log is generated for that session.
                 Three bracket layouts are supported and may be mixed on one line:
                   [k: v] [k: v] ...        one field per bracket
                   [k: v, k: v, ...]        comma-separated fields
                   [k1: v1 k2: v2]          space-separated fields
                 The last form occurs, for example, when rel_alt and abs_alt are
                 packed into a single bracket without a comma separator
                 (e.g. [rel_alt: 0.000 abs_alt: -37.276]).
                 Field-name aliases across drone families (Mavic, Air, Inspire,
                 Matrice, ...) are resolved automatically; see _FIELD_ALIASES.
                 Missing fields default to 0 / empty string rather than crashing.

Output (all files written to the same directory as the merged video):
- Per-cut video clip     : <label><N>.mp4
- Per-cut CSV flight log : <label><N>.csv  (frame numbers start at 0; only when SRT is present)
- Adjusted cuts file     : <stem>_adjusted.txt

  <label> is the nearest location label from --location-map, or 'unknown' if omitted.
  <N>     is a sequential counter per label within the session (e.g. two cuts at
          the same location yield A1.mp4/A1.csv and A2.mp4/A2.csv).

Directory structure:
  The script imposes no required folder layout — it works on any directory tree.
  For multi-drone/multi-day campaigns, the following structure is recommended
  (used for the Songdo dataset accompanying the paper cited above):

  PROCESSED/
  └── <ISO8601_date>/          # e.g. 2022-10-04, 2022-10-05, ...
      └── D<drone_id>/         # e.g. D1, D2, ..., D10
          └── <session>/       # e.g. AM1, AM2, PM1, PM2, ...
              ├── 0_merged.mp4
              ├── 0_merged.srt
              └── 0_merged.txt

Notes:
- Entry n of the merged SRT is taken as frame n of the merged video. merge_videos_and_logs.py
  from geo-trax 1.7.0 on writes the log that way, with a placeholder entry ([color_md :
  unlogged]) for every frame the drone did not log, such as each clip's last frame. A log
  merged by an earlier version has one entry fewer per clip and no placeholders: this is
  detected (by comparing the log with the merged video's frame count) and reported, since
  the frames of a flight's k-th clip then carry the entry of the frame k later. Merge such
  sessions again with merge_videos_and_logs.py --overwrite.
- The command exits with status 1 if any session could not be cut completely.
- Times that the drone writes with commas (2023-01-21 15:05:41,512,074) are saved with a decimal
  point (2023-01-21 15:05:41.512074), the form that geotrax reads.
- Placeholder and COPIED entries keep the position of the entry they were counted from, so
  they are left out of the GPS centroid that picks a cut's location label, like 'dummy'
  entries. The CSV's color_md column shows which frames they are.
- Clock jumps: the drone's clock sometimes jumps (by up to several seconds in the Songdo
  logs). The jumps of the whole flight are found in the merged SRT, and each cut is
  reported with the jumps before it (its times are on the clock after them, so they are
  shifted by their sum relative to the flight's start) and inside it (its times change
  time base there). The CSV keeps the times as logged; correcting them is a policy choice
  left to the user. Options: keep them as logged (each cut is on the clock as it ran);
  count the frames after a jump inside a cut on from the frame before it at the frame
  rate, so the cut keeps one time base (what Songdo Traffic v3 does); or, for Mavic 3
  clips, use the monotonic per-frame clock of the MP4's 'djmd' metadata stream, which runs
  on through recording pauses and sizes every jump, to re-time the frames on one base.
  tools/fix_timestamp_anomalies.py re-cuts around large jumps inside a cut.
- The --location-map JSON must follow this schema:
    {"<label>": [<latitude>, <longitude>], ...}
  Example (Songdo intersections used in the paper):
    {
      "A": [37.39611, 126.63283],
      "B": [37.39781, 126.63473],
      "C": [37.40039, 126.63749],
      "E": [37.39365, 126.63434],
      "F": [37.38938, 126.63724],
      "G": [37.39042, 126.63825],
      "H": [37.39537, 126.64476],
      "I": [37.38597, 126.63951],
      "J": [37.38815, 126.64189],
      "K": [37.39121, 126.64513],
      "L": [37.39335, 126.64749],
      "M": [37.38229, 126.64225],
      "N": [37.38577, 126.64577],
      "O": [37.38890, 126.64892],
      "P": [37.39108, 126.65109],
      "Q": [37.37802, 126.64548],
      "R": [37.37366, 126.64867],
      "S": [37.38018, 126.65492],
      "T": [37.38421, 126.65882],
      "U": [37.38862, 126.66307]
    }
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from geotrax.utils import flight_log as fl
from geotrax.utils.constants import VIDEO_FORMATS
from geotrax.utils.file_utils import get_keyframe_times, is_sidecar_file, set_video_rotation
from geotrax.utils.logging_utils import setup_logger

# Canonical CSV field name → known DJI SRT key aliases (case-insensitive).
# Covers bracket-delimited (Mavic 3, Air 3, ...) and comma-separated (older
# firmware / Inspire / Matrice) variants. First matching alias wins.
#
# Non-DJI or non-standard SRT users: inspect one subtitle block from your .srt
# file to find the actual key names your drone uses, then add them as extra
# aliases here.  No other code change is needed — _parse_srt_line and parse_srt
# will pick them up automatically.  If your drone writes a structurally
# different format (e.g. GPS as a single "GPS(lat,lon,alt)" field, or bare
# key=value pairs without brackets), you will need to extend _parse_srt_line.
_FIELD_ALIASES: dict[str, list[str]] = {
    'iso':       ['iso'],
    'shutter':   ['shutter'],
    'fnum':      ['fnum', 'f_num'],
    'ev':        ['ev'],
    'ct':        ['ct'],
    'color_md':  ['color_md', 'color_mode', 'color'],
    'focal_len': ['focal_len', 'focal_length', 'focal_mm'],
    'latitude':  ['latitude', 'lat'],
    'longitude': ['longitude', 'lon'],
    'rel_alt':   ['rel_alt', 'altitude_rel', 'altitude', 'height'],
    'abs_alt':   ['abs_alt', 'altitude_msl'],
}


def find_merged_videos(data_dir: Path, name_filter: str, logger: logging.Logger) -> list[Path]:
    videos = sorted(
        p for p in data_dir.rglob('*')
        if p.suffix.lower() in VIDEO_FORMATS and name_filter.lower() in p.stem.lower() and not is_sidecar_file(p)
    )
    logger.info(f"Found {len(videos)} merged video file(s) under '{data_dir}'.")
    return videos


def find_session_files(video_path: Path, logger: logging.Logger) -> dict[str, Path] | None:
    cuts_path = video_path.with_suffix('.txt')
    srt_path = video_path.with_suffix('.srt')

    if not cuts_path.exists():
        logger.warning(f"No cuts file '{cuts_path.name}' found next to '{video_path.name}', skipping.")
        return None

    srt: Path | None = srt_path if srt_path.exists() else None
    if srt is None:
        logger.info(f"No SRT flight log '{srt_path.name}' found; video will be cut without CSV output.")

    return {
        'merged_video': video_path,
        'merged_srt': srt,
        'cuts_txt': cuts_path,
    }


def load_location_map(path: Path, logger: logging.Logger) -> dict[str, tuple[float, float]]:
    try:
        with open(path, encoding='utf-8') as f:
            raw = json.load(f)
        location_map = {k: (float(v[0]), float(v[1])) for k, v in raw.items()}
        logger.info(f"Loaded {len(location_map)} location(s) from '{path}'.")
        return location_map
    except Exception as e:
        logger.error(f"Failed to load location map from '{path}': {e}")
        sys.exit(1)


# color_md values of entries whose position is not the drone's own for that frame
_NOT_OWN_POSITION = {'dummy', fl.UNLOGGED, fl.COPIED}


def read_merged_log(
    filepaths: dict[str, Path], jump_ms: float, logger: logging.Logger
) -> tuple[list[fl.SrtEntry] | None, list[fl.ClockJump]]:
    """Read the merged flight log, check it against the merged video, and find the flight's clock jumps.

    Entry n of the log is taken as frame n of the merged video. A log written by
    merge_videos_and_logs.py from geo-trax 1.7.0 on holds exactly one entry per frame; an older one
    holds one entry fewer per clip, so the entries of each clip after the first are early by as many
    frames as clips precede it, which is reported (the clips' frame counts are needed to correct it,
    so the fix is to merge the logs again).
    """
    if filepaths['merged_srt'] is None:
        return None, []
    try:
        entries, incomplete = fl.read_srt(filepaths['merged_srt'])
    except OSError as e:
        logger.error(f"Problem reading '{filepaths['merged_srt']}': {e}")
        return None, []
    if incomplete:
        noun = 'entry' if incomplete == 1 else 'entries'
        logger.warning(f"'{filepaths['merged_srt'].name}': {incomplete} incomplete {noun} left out.")
    try:
        frames, fps = fl.probe_video(filepaths['merged_video'])
    except (subprocess.CalledProcessError, OSError, ValueError) as e:
        logger.warning(f"Cannot count the frames of '{filepaths['merged_video'].name}' ({e}); the log is not checked.")
        return entries, []
    if len(entries) != frames:
        if len(entries) < frames and not any(entry.kind == 'unlogged' for entry in entries):
            logger.warning(
                f"'{filepaths['merged_srt'].name}' has {frames - len(entries)} entries fewer than the merged video has "
                "frames and no placeholder entries: it was merged before geo-trax 1.7.0, which left out each clip's "
                "unlogged last frame, so the times, positions and camera settings of the k-th clip of the flight "
                "(k = 0, 1, ...) belong to the frame k later. Merge the logs again with "
                "tools/merge_videos_and_logs.py --overwrite to align them."
            )
        else:
            logger.warning(f"'{filepaths['merged_srt'].name}' has {len(entries)} entries but the merged video has "
                           f"{frames} frames; entry n is still taken as frame n.")
    jumps = fl.clock_jumps(entries, fps, jump_ms)
    for jump in jumps:
        logger.info(f"Clock jump of {jump.size_ms / 1000:+.3f} s at merged frame {jump.frame}.")
    return entries, jumps


def report_jumps(label: str, cut_start: int, cut_end: int, jumps: list[fl.ClockJump], logger: logging.Logger) -> None:
    """Say which clock jumps of the flight come before a cut and which fall inside it.

    The times of a cut are on the drone's clock as it ran during the cut, i.e. after every earlier
    jump of the flight; a jump inside the cut changes the time base midway. A jump's frame is the
    first frame on the new clock, so a jump at the cut's first frame happened before the cut, and one
    at cut_end (the first frame after the cut) is not part of it. Whether and how to correct either is
    left to the user (see the module docstring).
    """
    def listed(selection: list[fl.ClockJump]) -> str:
        return ', '.join(f'{j.size_ms / 1000:+.3f} s at merged frame {j.frame}' for j in selection)

    before = [j for j in jumps if j.frame <= cut_start]
    inside = [j for j in jumps if cut_start < j.frame < cut_end]
    if before:
        total_s = sum(j.size_ms for j in before) / 1000
        logger.warning(f"Cut '{label}' follows {len(before)} clock jump(s) of the flight ({listed(before)}; "
                       f"{total_s:+.3f} s in all): its times are on the clock after them.")
    if inside:
        logger.warning(f"Cut '{label}' has {len(inside)} clock jump(s) inside it ({listed(inside)}): its times change "
                       "time base there.")


def process_session(
    filepaths: dict[str, Path],
    location_map: dict[str, tuple[float, float]],
    debug: bool,
    dry_run: bool,
    logger: logging.Logger,
    jump_ms: float = fl.DEFAULT_JUMP_MS,
) -> bool:
    """Make every cut of one merged video; return whether all of them succeeded."""
    intersections: dict[str, int] = {}

    all_cuts = get_cuts(filepaths['cuts_txt'], logger)
    if not all_cuts:
        return False

    try:
        perform_sanity_checks(all_cuts, filepaths, logger)
    except AssertionError as e:
        logger.error(str(e))
        return False

    all_cuts_adjusted = get_and_save_adjusted_cuts(all_cuts, filepaths, logger, debug, dry_run)
    entries, jumps = read_merged_log(filepaths, jump_ms, logger)

    complete = len(all_cuts_adjusted) == len(all_cuts)
    for cut_num in all_cuts_adjusted:
        cut_video_path, log_saved = cut_and_save_srt(
            filepaths, all_cuts_adjusted[cut_num], location_map, intersections, dry_run, logger, entries, jumps
        )
        video_saved = cut_and_save_video(filepaths, all_cuts_adjusted[cut_num], cut_video_path, debug, dry_run, logger)
        complete = complete and log_saved and video_saved
    return complete


def cut_and_save_srt(
    filepaths: dict[str, Path],
    cut: tuple[int, int, int],
    location_map: dict[str, tuple[float, float]],
    intersections: dict[str, int],
    dry_run: bool,
    logger: logging.Logger,
    entries: list[fl.SrtEntry] | None = None,
    jumps: list[fl.ClockJump] | None = None,
) -> tuple[Path, bool]:
    """Save the flight log of one cut; return the path for its video and whether the log was saved."""
    cut_start, cut_end, _ = cut
    session_dir = filepaths['merged_video'].parent

    if entries is None:
        label = determine_intersection(0.0, 0.0, location_map, logger)
        return get_cut_filepath(session_dir, label, intersections, '.mp4'), filepaths['merged_srt'] is None

    cut_flight_log: dict[str, list] = {
        'frame': [], 'timestamp': [], 'iso': [], 'shutter': [], 'fnum': [],
        'ev': [], 'ct': [], 'color_md': [], 'focal_len': [],
        'latitude': [], 'longitude': [], 'rel_alt': [], 'abs_alt': [],
    }
    for frame_num_local, entry in enumerate(entries[max(cut_start - 1, 0):max(cut_end - 1, 0)]):
        attr = parse_srt(entry.timestamp_text, entry.fields_line)

        cut_flight_log['frame'].append(frame_num_local)
        cut_flight_log['timestamp'].append(attr['time'])
        cut_flight_log['iso'].append(attr['iso'])
        cut_flight_log['shutter'].append(attr['shutter'])
        cut_flight_log['fnum'].append(attr['fnum'])
        cut_flight_log['ev'].append(attr['ev'])
        cut_flight_log['ct'].append(attr['ct'])
        cut_flight_log['color_md'].append(attr['color_md'])
        cut_flight_log['focal_len'].append(attr['focal_len'])
        cut_flight_log['latitude'].append(attr['latitude'])
        cut_flight_log['longitude'].append(attr['longitude'])
        cut_flight_log['rel_alt'].append(attr['rel_alt'])
        cut_flight_log['abs_alt'].append(attr['abs_alt'])

    own = [m not in _NOT_OWN_POSITION for m in cut_flight_log['color_md']]
    hover_lats = [x for x, keep in zip(cut_flight_log['latitude'], own, strict=True) if keep]
    hover_lons = [x for x, keep in zip(cut_flight_log['longitude'], own, strict=True) if keep]
    avg_lat = sum(hover_lats) / len(hover_lats) if hover_lats else 0.0
    avg_lon = sum(hover_lons) / len(hover_lons) if hover_lons else 0.0

    label = determine_intersection(avg_lat, avg_lon, location_map, logger)
    video_path = get_cut_filepath(session_dir, label, intersections, '.mp4')
    csv_path = video_path.with_suffix('.csv')
    report_jumps(video_path.stem, cut_start, cut_end, jumps or [], logger)

    if dry_run:
        logger.info(f"[DRY RUN] Would save cut flight log to '{csv_path}'.")
    else:
        try:
            pd.DataFrame(cut_flight_log).to_csv(csv_path, index=False)
            logger.info(f"Cut flight log saved to '{csv_path}'.")
        except Exception as e:
            logger.error(f"Problem saving '{csv_path}': {e}")
            return video_path, False

    return video_path, True


def cut_and_save_video(
    filepaths: dict[str, Path],
    cut: tuple[int, int, int],
    cut_video_path: Path,
    debug: bool,
    dry_run: bool,
    logger: logging.Logger,
) -> bool:
    """Cut one clip out of the merged video; return False when the cut or its rotation failed."""
    cut_start_adjusted, cut_end, rotation = cut
    # SRT frame numbering is 1-indexed; video is 0-indexed
    cut_start_adjusted -= 1
    cut_end -= 1

    cap = cv2.VideoCapture(str(filepaths['merged_video']))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    cmd = ['ffmpeg'] + ([] if debug else ['-v', 'quiet']) + [
        '-y', '-i', str(filepaths['merged_video']), '-ss', str(cut_start_adjusted / fps), '-to', str(cut_end / fps),
        '-c', 'copy', str(cut_video_path),
    ]

    if dry_run:
        logger.info(f"[DRY RUN] Would run: {shlex.join(cmd)}")
    else:
        logger.info(f"Running: {shlex.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode == 0:
            logger.info(f"Cut video saved to '{cut_video_path}'.")
        else:
            logger.error(f"ffmpeg exited with code {result.returncode} for '{filepaths['merged_video']}'.")
            return False

        if debug:
            verify_cut(filepaths, cut_video_path, cut_start_adjusted, cut_end, logger)

    if int(rotation) != 0 and not debug:
        if dry_run:
            logger.info(f"[DRY RUN] Would mark '{cut_video_path}' as rotated by {rotation} degrees counter-clockwise.")
        else:
            return set_video_rotation(cut_video_path, int(rotation), logger)
    return True


def verify_cut(
    filepaths: dict[str, Path],
    cut_video_path: Path,
    cut_start: int,
    cut_end: int,
    logger: logging.Logger,
    verify_n_frames: int = 10,
) -> None:
    total = cut_end - cut_start
    step = max(total // verify_n_frames, 1)
    merged_frames, cut_frames = [], []

    try:
        cap = cv2.VideoCapture(str(cut_video_path))
        logger.info(f"Cut video: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames @ {cap.get(cv2.CAP_PROP_FPS)} fps")
        for i in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            cut_frames.append(cap.read()[1])
    except Exception as e:
        logger.error(f"Problem reading '{cut_video_path}': {e}")
    finally:
        cap.release()

    try:
        cap = cv2.VideoCapture(str(filepaths['merged_video']))
        logger.info(f"Merged video: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames @ {cap.get(cv2.CAP_PROP_FPS)} fps")
        for i in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, cut_start + i)
            merged_frames.append(cap.read()[1])
    except Exception as e:
        logger.error(f"Problem reading '{filepaths['merged_video']}': {e}")
    finally:
        cap.release()

    for i, (mf, cf) in enumerate(zip(merged_frames, cut_frames)):
        if mf is None or cf is None:
            break
        rmse = np.sqrt(np.mean((mf.astype(float) - cf.astype(float)) ** 2))
        logger.info(f"RMSE local frame {i * step} vs global frame {cut_start + i * step}: {rmse:.4f}")
        cv2.imshow(f"diff {i}", cv2.absdiff(mf, cf))
        cv2.waitKey(200)
    cv2.destroyAllWindows()


def get_cut_filepath(
    session_dir: Path,
    label: str,
    intersections: dict[str, int],
    suffix: str,
) -> Path:
    intersections[label] = intersections.get(label, 0) + 1
    return session_dir / f"{label}{intersections[label]}{suffix}"


def determine_intersection(
    avg_lat: float,
    avg_lon: float,
    location_map: dict[str, tuple[float, float]],
    logger: logging.Logger,
) -> str:
    if not location_map:
        return 'unknown'
    if avg_lat == 0.0 or avg_lon == 0.0:
        logger.warning("Could not determine location label: SRT contained only 'dummy' values.")
        return 'unknown'
    return min(
        location_map,
        key=lambda lbl: math.sqrt(
            (location_map[lbl][0] - avg_lat) ** 2 + (location_map[lbl][1] - avg_lon) ** 2
        ),
    )


def _parse_srt_line(log_line: str) -> dict[str, str]:
    """Extract all key-value pairs from a DJI SRT log line.

    Handles three bracket layouts produced by different DJI drone families:
    - One field per bracket : [k: v] [k: v] ...
    - Comma-separated fields: [k: v, k: v, ...]
    - Space-separated fields : [k1: v1 k2: v2] (e.g. [rel_alt: 0.000 abs_alt: -37.276])
    Mixed layouts within a single line are also supported.
    """
    fields: dict[str, str] = {}
    for content in re.findall(r'\[([^\[\]]+)\]', log_line):
        for part in re.split(r',|\s+(?=\w+\s*:)', content):
            m = re.match(r'(\w+)\s*:\s*(.+)', part.strip())
            if m:
                fields[m.group(1).lower()] = m.group(2).strip()
    return fields


def _to_float(value: str) -> float:
    """Extract the leading numeric value from a string, ignoring unit suffixes (e.g. ' m', ' ft')."""
    m = re.search(r'[-+]?\d*\.?\d+', value)
    if not m:
        raise ValueError(f"no numeric value in '{value}'")
    return float(m.group())


def decimal_time(timestamp: str) -> str:
    """Write the drone's '...:41,512,074' as '...:41.512074'; a time with a decimal point stays as it is."""
    return re.sub(r'[.,](\d{3})(?:[.,](\d{3}))?$', lambda m: f".{m[1]}{m[2] or ''}", timestamp)


def parse_srt(timestamp_line: str, log_line: str) -> dict:
    """Parse one DJI SRT subtitle block into a flat attribute dict.

    Field names are normalised via _FIELD_ALIASES so that variant spellings
    across DJI drone families all map to the same canonical CSV column names.
    Missing fields are filled with safe defaults (0 / '') rather than raising.
    """
    raw = _parse_srt_line(log_line)

    resolved: dict[str, str] = {}
    for canonical, aliases in _FIELD_ALIASES.items():
        for alias in aliases:
            if alias in raw:
                resolved[canonical] = raw[alias]
                break

    def _s(key: str, default: str = '') -> str:
        return resolved.get(key, default)

    def _i(key: str, default: int = 0) -> int:
        val = resolved.get(key)
        if val is None:
            return default
        try:
            return int(_to_float(val))
        except ValueError:
            return default

    def _f(key: str, default: float = 0.0) -> float:
        val = resolved.get(key)
        if val is None:
            return default
        try:
            return _to_float(val)
        except ValueError:
            return default

    return {
        'time':      decimal_time(timestamp_line),
        'iso':       _i('iso'),
        'shutter':   _s('shutter', 'unknown'),
        'fnum':      _f('fnum'),
        'ev':        _f('ev'),
        'ct':        _i('ct'),
        'color_md':  _s('color_md', ''),
        'focal_len': _f('focal_len'),
        'latitude':  _f('latitude'),
        'longitude': _f('longitude'),
        'rel_alt':   _f('rel_alt'),
        'abs_alt':   _f('abs_alt'),
    }


def get_cuts(cuts_txt_path: Path, logger: logging.Logger) -> dict[int, tuple[int, int, int]]:
    try:
        with open(cuts_txt_path) as f:
            lines = [line.rstrip().split(',') for line in f if line.strip()]
    except Exception as e:
        logger.error(f"Problem reading '{cuts_txt_path}': {e}")
        return {}

    if not lines:
        logger.error(f"The file '{cuts_txt_path}' is empty!")
        return {}

    cuts = {}
    for cut_num, line in enumerate(lines, start=1):
        try:
            cut_start = int(line[0].strip())
            cut_end = int(line[1].strip())
        except (IndexError, ValueError):
            logger.error(f"Cut {cut_num}: '{','.join(line)}' in '{cuts_txt_path}' is not of the form 'start, end[, rotation]'.")
            return {}
        try:
            rotation = int(line[2].strip())
        except (IndexError, ValueError):
            rotation = 0
        cuts[cut_num] = (cut_start, cut_end, rotation)
    return cuts


def perform_sanity_checks(
    all_cuts: dict[int, tuple[int, int, int]],
    filepaths: dict[str, Path],
    logger: logging.Logger,
) -> None:
    cap = cv2.VideoCapture(str(filepaths['merged_video']))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    for cut_num, (cut_start, cut_end, rotation) in all_cuts.items():
        effective_end = frame_count if cut_end == -1 else cut_end
        assert cut_start > 0 and effective_end > 0, (
            f"Cut {cut_num}: 'cut_start' must be positive and 'cut_end' must be positive or -1 in '{filepaths['cuts_txt']}'"
        )
        assert cut_start < effective_end, (
            f"Cut {cut_num}: 'cut_start' >= 'cut_end' in '{filepaths['cuts_txt']}'"
        )
        assert effective_end - 1 <= frame_count, (
            f"Cut {cut_num}: 'cut_end' exceeds total frame count ({frame_count}) in '{filepaths['cuts_txt']}'"
        )
        assert rotation in {0, 90, 180, 270, -90, -180, -270}, (
            f"Cut {cut_num}: invalid rotation {rotation} in '{filepaths['cuts_txt']}'"
        )


def get_and_save_adjusted_cuts(
    all_cuts: dict[int, tuple[int, int, int]],
    filepaths: dict[str, Path],
    logger: logging.Logger,
    debug: bool = False,
    dry_run: bool = False,
) -> dict[int, tuple[int, int, int]]:
    """Move every cut's start to the first keyframe at or after it and save the result.

    A cut without one is left out. The comparison is made in whole frames: ffprobe gives the keyframe
    times to a microsecond, so in seconds a start right at a keyframe could lie after it, and the cut
    would lose the frames up to the next one.
    """
    cap = cv2.VideoCapture(str(filepaths['merged_video']))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    try:
        key_frames_arr = get_keyframe_times(filepaths['merged_video'])
    except (subprocess.CalledProcessError, OSError) as e:
        logger.error(f"Failed to retrieve keyframes from '{filepaths['merged_video']}': {e}")
        sys.exit(1)
    key_frames = key_frames_arr.tolist()

    all_cuts_adjusted: dict[int, tuple[int, int, int]] = {}
    for cut_num, (cut_start, cut_end, rotation) in all_cuts.items():
        resolved_end = frame_count if cut_end == -1 else cut_end
        # SRT is 1-indexed; convert to 0-indexed for keyframe comparison
        cut_start_0 = cut_start - 1
        diffs = np.round(key_frames_arr * fps) - cut_start_0
        if not (diffs >= 0).any():
            logger.error(f"Cut {cut_num}: there is no keyframe at or after frame {cut_start}; leaving this cut out.")
            continue
        i_closest = int(np.where(diffs >= 0, diffs, np.inf).argmin())
        closest_kf = float(key_frames[i_closest])
        cut_start_adjusted = round(closest_kf * fps) + 1  # back to 1-indexed
        if cut_start_adjusted >= resolved_end:
            logger.error(f"Cut {cut_num}: the first keyframe at or after frame {cut_start} is frame {cut_start_adjusted}, "
                         f"which is not before the cut end ({resolved_end}); leaving this cut out.")
            continue

        all_cuts_adjusted[cut_num] = (cut_start_adjusted, resolved_end, rotation)
        if debug or dry_run:
            logger.info(
                f"Cut {cut_num}: start adjusted from {cut_start} to {cut_start_adjusted} "
                f"(keyframe at {closest_kf:.4f}s)."
            )

    adjusted_txt = filepaths['cuts_txt'].with_stem(filepaths['cuts_txt'].stem + '_adjusted')
    if dry_run:
        logger.info(f"[DRY RUN] Would save adjusted cuts to '{adjusted_txt}'.")
    else:
        with open(adjusted_txt, 'w') as f:
            for cut in all_cuts_adjusted.values():
                f.write("{},{},{}\n".format(*cut))
        logger.info(f"Adjusted cuts saved to '{adjusted_txt}'.")

    return all_cuts_adjusted


_SRT_EXTS = {'.srt'}


def _cleanup_merged_files(merged_videos: list[Path], dry_run: bool, logger: logging.Logger) -> None:
    to_delete: list[Path] = []
    for video_path in merged_videos:
        to_delete.append(video_path)
        for p in video_path.parent.iterdir():
            if p.stem == video_path.stem and p.suffix.lower() in _SRT_EXTS:
                to_delete.append(p)

    if not to_delete:
        return

    if dry_run:
        logger.info("[DRY RUN] Would permanently delete the following merged source files:")
        for p in to_delete:
            logger.info(f"  {p}")
        return

    logger.warning("The following merged source files will be permanently deleted:")
    for p in to_delete:
        logger.warning(f"  {p}")

    try:
        answer = input("\nProceed with deletion? [y/N] ").strip().lower()
    except EOFError:
        answer = ''

    if answer not in ('y', 'yes'):
        logger.info("Cleanup cancelled.")
        return

    for p in to_delete:
        p.unlink(missing_ok=True)
        logger.info(f"Deleted '{p}'.")
    logger.info(f"Cleanup complete: {len(to_delete)} file(s) deleted.")


def parse_cli_args() -> argparse.Namespace:
    """Parse command-line arguments for the cut_merged_videos tool."""
    parser = argparse.ArgumentParser(
        description="Recursively cut merged drone videos and DJI SRT flight logs into per-location clips."
    )
    parser.add_argument('data_dir', type=Path,
                        help="Root directory to search recursively for merged video files.")
    parser.add_argument('--location-map', '-lm', type=Path, default=None,
                        help="Path to a JSON file mapping location labels to [lat, lon]; if omitted, cuts are labeled 'unknown'.")
    parser.add_argument('--name-filter', '-nf', type=str, default='merged',
                        help="Keyword in the video filename used to identify merged sessions (default: 'merged').")
    parser.add_argument('--cleanup', action='store_true',
                        help="Delete the merged source files (video + SRT flight log) of every session whose cuts all succeeded; prompts for confirmation before deleting (default: off).")
    parser.add_argument('--dry-run', '-dr', action='store_true',
                        help="Simulate the full pipeline without writing any files or running ffmpeg; logs all actions that would be taken (default: off).")
    parser.add_argument('--jump-ms', '-jm', type=float, default=fl.DEFAULT_JUMP_MS,
                        help='Report a step of the drone clock between two consecutive logged frames below 0 or '
                             f'above this many milliseconds as a clock jump (default: {fl.DEFAULT_JUMP_MS:g}).')
    parser.add_argument('--debug', '-d', action='store_true',
                        help="Enable verbose ffmpeg output and OpenCV frame-level verification (default: off).")
    parser.add_argument('--log-path', '-lp', type=Path, default=None,
                        help="Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.")
    parser.add_argument('--quiet', '-q', action='store_true',
                        help="Reduce console verbosity to important messages only (default: show INFO-level detail).")
    return parser.parse_args()


def main() -> None:
    """Command-line entry point."""
    args = parse_cli_args()
    logger = setup_logger(Path(__file__).stem, verbose=not args.quiet, log_path=args.log_path)

    location_map: dict[str, tuple[float, float]] = {}
    if args.location_map:
        location_map = load_location_map(args.location_map, logger)

    merged_videos = find_merged_videos(args.data_dir, args.name_filter, logger)
    if not merged_videos:
        logger.warning(f"No *{args.name_filter}* video files found under '{args.data_dir}'.")
        return

    completed, failed = [], []
    for video_path in tqdm(merged_videos, desc="Processing sessions", unit="video"):
        filepaths = find_session_files(video_path, logger)
        if filepaths is None:
            continue
        logger.info(f"Processing '{video_path}'.")
        complete = process_session(filepaths, location_map, args.debug, args.dry_run, logger, args.jump_ms)
        (completed if complete else failed).append(video_path)

    if args.cleanup:
        _cleanup_merged_files(completed, args.dry_run, logger)

    logger.notice(f"Done: {'(dry-run) ' if args.dry_run else ''}processed {len(merged_videos)} merged video session(s).")
    if failed:
        listed = '\n  '.join(str(video_path) for video_path in failed)
        logger.error(f"{len(failed)} session(s) could not be cut completely:\n  {listed}")
        sys.exit(1)


if __name__ == '__main__':
    main()
