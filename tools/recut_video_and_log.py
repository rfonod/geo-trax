#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""
recut_video_and_log.py - Video and Flight Log Re-cutting Tool

This script re-cuts video files and their corresponding flight logs according to specified frame ranges.
It performs keyframe-aligned cutting to avoid re-encoding and maintains synchronization between video
and CSV flight data.

The tool reads cut specifications from a text file and applies them to both the video and its
associated flight log, adjusting frame numbers and timestamps accordingly.

Usage:
  python tools/recut_video_and_log.py <input_video> [<cuts>] [options]
  python tools/recut_video_and_log.py <input_video> --start <frame> --end <frame> [options]

Arguments:
  input_video : Path to the input video file to be cut.
  cuts        : Path to the cuts specification file (optional; mutually exclusive with --start/--end).

Options:
  -h, --help              : Show this help message and exit.
  -i, --input-csv <path>  : Full path to the input CSV flight log (default: same directory and stem as
                            the input video, tried with both .csv and .CSV extensions).
  -s, --start <frame>     : Cut start frame number (mutually exclusive with <cuts>; requires --end).
  -e, --end <frame>       : Cut end frame number (exclusive), -1 for end of video (mutually exclusive
                            with <cuts>; requires --start).
  -r, --rotate <deg>      : Optional counter-clockwise rotation in degrees (0, ±90, ±180, ±270).
  -o, --output <path>     : Full file path for the output video, including filename and extension
                            (e.g., /path/to/cut.MP4); the companion CSV log is saved to the same path
                            with the extension replaced by .csv or .CSV to match the video suffix.
                            Default: <input_video_dir>/<input_video_stem>_cut<ext> with a matching CSV
                            saved alongside it.
  -ec, --exact-cut        : Perform exact frame cutting with re-encoding (slower but precise; default: off).
  -b, --bitrate <rate>    : Video bitrate, used only with --exact-cut (e.g., '5M', '10000k'; default: auto).
  -d, --debug             : Run in debug mode with frame verification and detailed output (default: off).
  -lp, --log-path <str>   : Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.
  -q, --quiet             : Reduce console verbosity to important messages only (default: show INFO-level detail).

Cut File Format:
  cut_start_frame_number, cut_end_frame_number, [rotation]

  Where:
  - cut_start_frame_number : Frame where the cut video should start
  - cut_end_frame_number   : First frame no longer included in the cut (exclusive; -1 for end of video)
  - rotation               : Optional counter-clockwise rotation in degrees (0, ±90, ±180, ±270)

Examples:
1. Basic video cutting:
   python tools/recut_video_and_log.py video.MP4 cuts.txt

2. Cut with custom output path:
   python tools/recut_video_and_log.py video.MP4 cuts.txt --output cut_video.MP4

3. Debug mode with verification:
   python tools/recut_video_and_log.py video.MP4 cuts.txt --debug

4. Cut specified directly via CLI (no cuts file):
    python tools/recut_video_and_log.py video.MP4 --start 120 --end 540 --rotate 90 --output cut_video.MP4

Input:
- Video file (any format supported by ffmpeg)
- CSV flight log expected alongside the video with the same stem and .CSV extension
  (optional; skipped if absent or missing a 'frame' column)
- Cuts file with a single line specifying the frame range and optional rotation
  (omit if using --start/--end instead)

Output:
- Cut video saved to the --output path, or to the input video's directory as <stem>_cut<ext>
- Cut CSV log saved alongside the output video with the same stem and .csv/.CSV extension
- Debug verification output (if --debug is enabled)

Notes:
- By default, the cut start is moved to the first keyframe at or after it to avoid re-encoding (fast);
  the end frame is kept as given, since stream copy can stop at any frame
- The cut end is exclusive in both the video (ffmpeg -to) and the CSV, so the cut log has exactly
  one row per frame of the cut video
- Use --exact-cut to cut at exact frames with re-encoding (slower but precise); it is also needed
  for a cut without a keyframe between its start and its end
- Flight log is optional; if not found or missing 'frame' column, only video will be cut
- Frame numbers in the CSV are adjusted relative to the new cut start
- Rotation is applied at metadata level without re-encoding
- Debug mode verifies cut accuracy by comparing frame differences
- Exits with status 1 if the video, its rotation or the flight log could not be cut
"""

import argparse
import logging
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geotrax.utils.file_utils import get_keyframe_times, set_video_rotation
from geotrax.utils.logging_utils import setup_logger


def process_cutting(filepaths: dict[str, Path], logger: logging.Logger, cuts: tuple[int, int, int] = None, debug: bool = False, exact_cut: bool = False, bitrate: str = None) -> None:
    if cuts is None:
        cuts = get_cuts(filepaths, logger)
    perform_sanity_checks(cuts, filepaths)
    cuts_adjusted = get_adjusted_cuts(cuts, filepaths, logger, debug, exact_cut)
    video_saved = cut_and_save_video(filepaths, cuts_adjusted, logger, debug, exact_cut, bitrate)
    csv_saved = cut_and_save_csv(filepaths, cuts_adjusted, logger, debug)
    if not (video_saved and csv_saved):
        sys.exit(1)


def cut_and_save_video(filepaths: dict[str, Path], cuts: tuple[int, int, int], logger: logging.Logger, debug: bool = False, exact_cut: bool = False, bitrate: str = None) -> bool:
    """Cut the video with ffmpeg; return False when the cut or its rotation failed."""
    cut_start, cut_end, rotation = cuts
    input_video = str(filepaths["input_video"])
    output_video = str(filepaths["output_video"])

    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # Choose cutting mode; commands are argument lists (no shell), so any path is passed verbatim
    cmd = ['ffmpeg'] + ([] if debug else ['-v', 'quiet']) + ['-y', '-i', input_video]
    if exact_cut:
        # Exact frame cutting with re-encoding
        cmd += ['-ss', str(cut_start / fps)]
        if cut_end != -1:
            cmd += ['-to', str(cut_end / fps)]
        if bitrate:
            cmd += ['-b:v', bitrate]
        cmd += ['-async', '1', '-strict', '-2', output_video]
    else:
        # Fast keyframe-aligned cutting without re-encoding
        if cut_start > 0:
            cmd += ['-ss', str(cut_start / fps)]
        if cut_end != -1:
            cmd += ['-to', str(cut_end / fps)]
        cmd += ['-c', 'copy', output_video]

    logger.info(f"Running the following command: {shlex.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode == 0:
        logger.notice(f"Cut video saved to '{output_video}'")
    else:
        logger.error(f"ffmpeg exited with code {result.returncode} for '{input_video}'")
        return False
    if debug:
        verify_cut(filepaths, cut_start, cut_end, logger, debug)

    # if needed, perform counter-clockwise rotation (metadata level rotation, no re-encoding needed)
    if int(rotation) != 0 and not debug:
        return set_video_rotation(filepaths["output_video"], int(rotation), logger)
    return True


def cut_and_save_csv(filepaths: dict[str, Path], cuts: tuple[int, int, int], logger: logging.Logger, debug: bool = False) -> bool:
    """Cut the flight log to the same frames; return False on an error, but not for a missing log."""
    input_csv = filepaths["input_csv"]
    output_csv = filepaths["output_csv"]

    # Check if CSV file exists
    if not input_csv.exists():
        logger.warning(f"No flight log found at '{input_csv}', skipping CSV cutting.")
        return True

    cut_start = cuts[0]
    cut_end = cuts[1]
    if cut_end == -1:
        cap = cv2.VideoCapture(str(filepaths["input_video"]))
        cut_end = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    try:
        df = pd.read_csv(input_csv)
        # Check if 'frame' column exists
        if 'frame' not in df.columns:
            logger.warning(f"'frame' column not found in '{input_csv}', skipping CSV cutting.")
            return True
        df = df[(df['frame'] >= cut_start) & (df['frame'] < cut_end)]
        df['frame'] = df['frame'] - cut_start
        df.to_csv(output_csv, index=False)
        logger.notice(f"Saved the cut flight log to '{output_csv}'")
    except Exception as e:
        logger.error(f"Problem with cutting the flight log '{input_csv}': {e}")
        return False
    return True


def verify_cut(
    filepaths: dict[str, Path], cut_start: int, cut_end: int, logger: logging.Logger, debug=False, verify_N_frames: int = 30
) -> None:
    input_video = str(filepaths["input_video"])
    output_video = str(filepaths["output_video"])

    if cut_end == -1:
        cap = cv2.VideoCapture(input_video)
        cut_end = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        cap.release()
    total_frame_count = cut_end - cut_start
    verify_every_nth_frame = total_frame_count // verify_N_frames
    input_frames_selected, cut_frames_selected = [], []

    try:
        cap = cv2.VideoCapture(input_video)
    except Exception as e:
        logger.error(f"Problem with reading '{input_video}': {e}")
    else:
        logger.info(f"Total number of frames in the input video: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
        logger.info(f"FPS of the input video: {cap.get(cv2.CAP_PROP_FPS)}")
        i = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if i >= cut_start and (i - cut_start) % verify_every_nth_frame == 0:
                input_frames_selected.append(frame)
            i += 1
    finally:
        cap.release()

    try:
        cap = cv2.VideoCapture(output_video)
    except Exception as e:
        logger.error(f"Problem with reading '{output_video}': {e}")
    else:
        logger.info(f"Total number of frames in the cut video: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
        logger.info(f"FPS of the cut video: {cap.get(cv2.CAP_PROP_FPS)}")
        i = 0
        while cap.isOpened() and i < cut_end:
            ret, frame = cap.read()
            if not ret:
                break
            if i % verify_every_nth_frame == 0:
                cut_frames_selected.append(frame)
            i += 1
    finally:
        cap.release()

    for i, imgs_i in enumerate(zip(input_frames_selected, cut_frames_selected)):
        img_input_i, img_cut_i = imgs_i
        if img_input_i is None or img_cut_i is None:
            logger.error(f"Problem with reading frame {i} from the input/cut video")
            break
        img_diff = cv2.absdiff(img_input_i, img_cut_i)
        img_diff_rmse = np.sqrt(np.mean(img_diff**2))
        logger.info(
            f"({i}) Mean RMSE of the cut frame #: {i * verify_every_nth_frame} wrt input frame #: {cut_start + i * verify_every_nth_frame} is: {img_diff_rmse}"
        )
        if debug:
            cv2.imshow(f"image {i}", img_diff)
            cv2.waitKey(200)
            # k = cv2.waitKey(0) & 0xFF
            # if k == ord('q'):
            #     break
    if debug:
        cv2.destroyAllWindows()


def get_adjusted_cuts(
    cuts: tuple[int, int, int], filepaths: dict[str, Path], logger: logging.Logger, debug: bool = False, exact_cut: bool = False
) -> tuple[int, int, int]:
    """Move the cut's start to the first keyframe at or after it, unless the cut is exact.

    The comparison is made in whole frames: ffprobe gives the keyframe times to a microsecond, so in
    seconds a start right at a keyframe could lie after it, and the cut would lose the frames up to
    the next one.
    """
    cut_start = cuts[0]
    cut_end = cuts[1]

    # Skip keyframe adjustment if exact cutting is requested
    if exact_cut:
        logger.info(f"Exact cutting enabled: cutting from frame {cut_start} to frame {cut_end} (with re-encoding).")
        return cuts

    cap = cv2.VideoCapture(str(filepaths['input_video']))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    key_frames_arr = get_keyframe_times(filepaths['input_video'])
    key_frames = key_frames_arr.tolist()

    # Find the closest key-frame (from right) for the provided cut_start
    if cut_start == 0:
        key_frames_diffs_start = np.round(key_frames_arr * fps)
        i_key_frame_closest_start = 0
    else:
        key_frames_diffs_start = np.round(key_frames_arr * fps) - cut_start
        if not (key_frames_diffs_start >= 0).any():
            logger.critical(
                f"There is no keyframe at or after the cut start ({cut_start}). Choose an earlier cut start or use --exact-cut."
            )
            sys.exit(1)
        i_key_frame_closest_start = np.where(key_frames_diffs_start >= 0, key_frames_diffs_start, np.inf).argmin()

    closest_key_frame_start = float(key_frames[i_key_frame_closest_start])
    cut_start_adjusted = round(closest_key_frame_start * fps)

    if cut_start_adjusted != cut_start:
        frame_diff_start = cut_start_adjusted - cut_start
        logger.info(f"Adjusted cut start from frame {cut_start} to frame {cut_start_adjusted} (+{frame_diff_start} frames to nearest keyframe).")
    else:
        logger.info(f"Requested cut start frame {cut_start} is already at a keyframe.")

    if cut_end != -1 and cut_start_adjusted >= cut_end:
        logger.critical(
            f"The first keyframe at or after the cut start ({cut_start}) is frame {cut_start_adjusted}, which is not "
            f"before the cut end ({cut_end}). Choose a later cut end or use --exact-cut."
        )
        sys.exit(1)

    if debug:
        logger.info("Key frames (in sec): %s", key_frames)
        logger.info("Key frame diffs wrt cut_start (in frames): %s", key_frames_diffs_start)
        logger.info("Closest (from right) key frame for start (in sec): %s", closest_key_frame_start)
        logger.info(f"Original cut start ({cut_start}) adjusted to {cut_start_adjusted}")

    return (cut_start_adjusted, cut_end, cuts[2])


def get_cuts(filepaths: dict[str, Path], logger: logging.Logger) -> tuple[int, int, int]:
    try:
        with open(filepaths['cuts_txt']) as f:
            cuts = [line.rstrip().split(',') for line in f if line.strip()]
    except FileNotFoundError:
        logger.critical(f"Problem with reading '{filepaths['cuts_txt']}'")
        sys.exit(1)

    if len(cuts) == 0:
        logger.critical(f"The file '{filepaths['cuts_txt']}' is empty!")
        sys.exit(1)
    elif len(cuts) > 1:
        logger.critical(f"The file '{filepaths['cuts_txt']}' contains more than one line!")
        sys.exit(1)
    else:
        cuts = cuts[0]
        try:
            cut_start = int(cuts[0].strip())
            cut_end = int(cuts[1].strip())
        except (IndexError, ValueError):
            logger.critical(f"The line '{','.join(cuts)}' in '{filepaths['cuts_txt']}' is not of the form 'start, end[, rotation]'.")
            sys.exit(1)
        try:
            cut_video_rotate = int(cuts[2].strip())
        except (IndexError, ValueError):
            cut_video_rotate = 0

    logger.info(f"Requested to cut the input video from frame {cut_start} to frame {cut_end} with rotation {cut_video_rotate}.")
    cuts = (cut_start, cut_end, cut_video_rotate)
    return cuts


def perform_sanity_checks(cuts: tuple[int, int, int], filepaths: dict[str, Path]) -> None:
    cap = cv2.VideoCapture(str(filepaths["input_video"]))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    cut_start, cut_end, rotation = cuts
    assert cut_start >= 0, f"Error, 'cut_start' must be non-negative numbers in {filepaths['cuts_txt']}"
    if cut_end == -1:
        cut_end = frame_count - 1
    assert cut_start < cut_end, f"Error, 'cut_start' >= 'cut_end' in {filepaths['cuts_txt']}"
    assert cut_end <= frame_count - 1, (
        f"Error, 'cut_end' in {filepaths['cuts_txt']} is greater than the total number of frames in the input video"
    )
    assert rotation in {0, 90, 180, 270, -90, -180, -270}, (
        f"Error, invalid rotation specified in {filepaths['cuts_txt']}"
    )


def _default_csv_path(video_path: Path) -> Path:
    """Return the companion CSV path for a video, trying both .csv and .CSV.

    Prefers the case that matches the video suffix; falls back to the other
    case so that e.g. a .mp4 video paired with a .CSV log is still found on
    case-sensitive file systems.
    """
    primary = video_path.with_suffix('.csv' if video_path.suffix.islower() else '.CSV')
    fallback = video_path.with_suffix('.CSV' if video_path.suffix.islower() else '.csv')
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return primary  # neither exists; return primary so the later warning names the expected path


def parse_cli_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Cut video and flight log according to specified frame ranges.")
    parser.add_argument('input_video', type=Path, help="File path to the input video")
    parser.add_argument('cuts', type=Path, nargs='?', help="Path to the cuts specification file (mutually exclusive with --start/--end)")
    parser.add_argument('--input-csv', '-i', type=Path, default=None, help="Full path to the input CSV flight log (default: same directory and stem as the input video, trying .csv/.CSV in both cases)")
    parser.add_argument('--start', '-s', type=int, help="Cut start frame number (mutually exclusive with <cuts>; requires --end)")
    parser.add_argument('--end', '-e', type=int, help="Cut end frame number, -1 for end of video (mutually exclusive with <cuts>; requires --start)")
    parser.add_argument('--rotate', '-r', type=int, default=None, help="Optional counter-clockwise rotation in degrees (0, ±90, ±180, ±270)")
    parser.add_argument('--output', '-o', type=Path, default=None, help="Full file path for the output video (e.g., /path/to/cut.MP4); companion CSV saved alongside with matching .csv/.CSV extension. Default: <video_dir>/<stem>_cut<ext> with a matching CSV.")
    parser.add_argument('--exact-cut', '-ec', action='store_true', help="Perform exact frame cutting with re-encoding (slower but precise)")
    parser.add_argument('--bitrate', '-b', type=str, default=None, help="Video bitrate, used only with --exact-cut (e.g., '5M', '10000k'; default: auto)")
    parser.add_argument('--debug', '-d', action='store_true', help="Run in debug mode with frame verification and detailed output")
    parser.add_argument('--log-path', '-lp', type=Path, default=None, help="Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.")
    parser.add_argument('--quiet', '-q', action='store_true', help="Reduce console verbosity to important messages only (default: show INFO-level detail).")
    return parser.parse_args()


def main() -> None:
    """Command-line entry point."""
    args = parse_cli_args()
    logger = setup_logger(Path(__file__).stem, verbose=not args.quiet, log_path=args.log_path)

    # CSV suffix mirrors the video extension case for output file naming
    csv_suffix = '.csv' if args.input_video.suffix.islower() else '.CSV'

    # Setup input file paths
    filepaths = {
        'input_video': args.input_video,
        'input_csv': args.input_csv if args.input_csv else _default_csv_path(args.input_video),
    }

    # Determine cuts source: CLI args or cuts file
    cuts: tuple[int, int, int] = None
    if args.start is not None or args.end is not None:
        # Require both start and end when using CLI-based cuts
        if args.start is None or args.end is None:
            raise SystemExit("When using --start/--end, both must be provided.")
        rotation = args.rotate if args.rotate is not None else 0
        cuts = (int(args.start), int(args.end), int(rotation))
        filepaths['cuts_txt'] = Path('<cli-args>')  # Placeholder for error messages
    else:
        if not args.cuts:
            raise SystemExit("You must provide either a cuts file or --start and --end via CLI.")
        filepaths['cuts_txt'] = args.cuts

    # Setup output file paths
    if args.output:
        filepaths['output_video'] = args.output
        output_csv_suffix = '.csv' if args.output.suffix.islower() else '.CSV'
        filepaths['output_csv'] = args.output.with_suffix(output_csv_suffix)
    else:
        filepaths['output_video'] = args.input_video.with_name(f"{args.input_video.stem}_cut{args.input_video.suffix}")
        filepaths['output_csv'] = args.input_video.with_name(f"{args.input_video.stem}_cut{csv_suffix}")

    # Process cutting - both paths converge here
    process_cutting(filepaths, logger, cuts=cuts, debug=args.debug, exact_cut=args.exact_cut, bitrate=args.bitrate)


if __name__ == '__main__':
    main()
