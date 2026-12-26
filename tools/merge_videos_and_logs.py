#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Sohyeong Kim (sohyeong.kim@epfl.ch) and Robert Fonod (robert.fonod@ieee.org)

"""
merge_videos_and_logs.py - Video and Flight Log Merging Tool

Merges multiple per-flight video files and their DJI SRT flight logs from one or
more session directories into merged video and SRT files, one pair per session.

DJI drones automatically split continuous recordings into multiple smaller files
(typically capped at ~4 GB to remain within FAT32 file-system limits), so a single
hover session produces several .mp4/.srt file pairs. This tool concatenates them in
sorted filename order into a single .mp4 and a single .srt that span the full session.
The merged .srt holds exactly one entry per frame of the merged video: entry n belongs
to frame n (see 'Frame alignment' below).

The merged files serve as input to tools/cut_merged_videos_and_logs.py, which cuts
them into labelled clips according to user-defined cut specification files. Cutting
points must be defined by the user — either manually by inspecting the merged video
or with an automated scene-change detector. An optional location map can then be
supplied to auto-label each clip with the nearest named location (e.g. an intersection
ID); this is what determines the output filenames, not the cutting itself.

This tool was developed for the Songdo Traffic dataset accompanying:
  Fonod et al., "Advanced computer vision for extracting georeferenced vehicle
  trajectories from drone imagery," Transportation Research Part C, 2025.
  https://doi.org/10.1016/j.trc.2025.105205
In the Songdo experiment, each drone monitored multiple intersections per session,
moving between them to maximise coverage. Merging the split files into one merged
video per session allows the downstream cutting tool to produce one clip per
intersection from a single merged source.

Usage:
  python tools/merge_videos_and_logs.py <source_dir> [options]

Arguments:
  source_dir : Root directory to search recursively for per-flight video files.
               Can be a single session directory or the root of an entire experiment
               (all session sub-directories are discovered automatically).

Options:
  -h, --help                 : Show this help message and exit.
  -od, --output-dir <path>   : Root directory for merged output files. The
                               subdirectory structure under <source_dir> is mirrored
                               here (default: <source_dir>, i.e. merged files are
                               written into each session directory alongside the raws).
  -os, --output-stem <str>   : Stem for merged output filenames (default: '0_merged').
                               Produces <output_stem>.mp4 and <output_stem>.srt per session.
  -ve, --video-ext <str>     : Video file extension to search for, including the leading
                               dot (default: '.MP4'). Case-insensitive.
  -jm, --jump-ms <float>     : Report a step of the drone clock between two consecutive
                               logged frames below 0 or above this many milliseconds as a
                               clock jump (default: 100).
  -ow, --overwrite           : Overwrite existing merged output files (default: skip).
  -dr, --dry-run             : Simulate merging without writing any files (default: off).
  -lp, --log-path <str>      : Where to write logs: a directory or a full file path;
                               defaults to a platform-specific log directory.
  -q, --quiet                : Reduce console verbosity to important messages only
                               (default: show INFO-level detail).

Examples:
1. Merge a single session:
   python tools/merge_videos_and_logs.py /path/to/RAW/2022-10-04/D1/AM1 \\
     --output-dir /path/to/PROCESSED/2022-10-04/D1/AM1

2. Merge all sessions across an entire experiment in one pass:
   python tools/merge_videos_and_logs.py /path/to/RAW --output-dir /path/to/PROCESSED

3. Dry run to preview what would be merged across a full experiment:
   python tools/merge_videos_and_logs.py /path/to/RAW --output-dir /path/to/PROCESSED --dry-run

4. Re-merge, overwriting previously merged files:
   python tools/merge_videos_and_logs.py /path/to/RAW --output-dir /path/to/PROCESSED --overwrite

Input:
- One or more session directories, each containing per-flight video files
  (e.g. DJI_0001.MP4, DJI_0002.MP4) and their companion DJI SRT flight logs
  (e.g. DJI_0001.SRT, DJI_0002.SRT). Files within each session are sorted by
  filename — DJI names files with monotonically increasing counters (DJI_0001,
  DJI_0002, ...) and files are typically copied directly from the drone without
  renaming, so filename order equals recording order. No SRT timestamp inspection
  is needed.
  Some DJI drones append '_trimmed' to the last video in a series
  (e.g. DJI_0212_trimmed.mp4) while the companion SRT keeps the base stem
  (DJI_0212.SRT); both exact and base-stem lookups are performed automatically.
  Video files are validated with ffprobe before merging; corrupted files are skipped.

Output (per discovered session, written to the mirrored path under <output_dir>):
- <output_stem>.mp4 : Merged video (stream-copy concatenation, no re-encoding).
- <output_stem>.srt : Merged DJI SRT flight log, one entry per merged video frame, with
                      SRT time codes and frame counters renumbered for the merged video.
                      Written only when at least one SRT companion is found.

Frame alignment (changed in geo-trax 1.7.0):
- Entry n of a clip's SRT (counted from 1) belongs to the clip's video frame n. A DJI clip
  has one frame more than its SRT has entries, so its last frame is unlogged. Each clip's
  frames are counted with ffprobe, and every frame its SRT does not cover gets a
  placeholder entry marked [color_md : unlogged], with the position and camera settings of
  the entry it is counted from and a time counted on at the video's frame rate from the
  last logged frame before it (or back from the first one after it, at the start of a
  session). Before 1.7.0 the placeholders were missing, so the frames of a flight's k-th
  clip (k = 0, 1, ...) took the entry of the frame k later: times and positions up to a few
  frames late, with a two-frame step where one clip ended and the next began. Merge such
  sessions again with --overwrite.
- A clip whose SRT does not hold one entry fewer than its frames is reported:
  * fewer entries (an SRT the drone stopped writing, or none at all): the frames it does
    not cover get placeholders. An entry cut off midway is left out first. A missing SRT
    in the middle of a session no longer stops the SRT merge; when the run of
    placeholders crosses into another clip, the time it predicts for the next logged frame
    is checked, and a mismatch (a recording pause or a clock jump) is reported, since
    those times are then approximate;
  * more entries (e.g. a clip trimmed after recording, whose SRT still covers the whole
    clip): the first entries are used, one per frame, which is right when the trim removed
    the end of the clip.
- Entries a drone wrote as copies of one entry where the real SRT was missing (marked
  [color_md : COPIED]) keep their marker and are re-timed like placeholders.
- Every jump of the drone's clock in the flight (a step between two consecutive logged
  frames of one clip below 0 or above --jump-ms) is reported with its merged frame, clip
  and size, whether it falls in a hover or in transit. The times are left as logged;
  the cutting tool says which cuts follow or contain a jump (see its docstring for the
  options to correct them).

Notes:
- Video merging uses ffmpeg stream-copy (no quality loss, very fast).
- SRT merging is implemented in pure Python; no additional dependencies are required
  beyond the core geo-trax install. Both 'FrameCnt : N' and 'SrtCnt : N' counter
  formats used across DJI drone families are handled automatically.
- GPS coordinates and other telemetry fields in the SRT content are preserved
  verbatim from the original per-flight files.
- The cutting tool takes entry n of the merged SRT as frame n of the merged video, which
  the frame alignment above makes true.
- Frames are counted with ffprobe (the container's frame count, or the number of video
  packets where the container has none); a clip that cannot be probed stops the SRT merge
  of its session.
- Existing output files are skipped unless --overwrite is specified.
- Files named <output_stem>.* are never taken as input, so a re-run into the default
  output location (<source_dir>) cannot merge a previous merged video into itself.
  Keeping <source_dir> and <output_dir> as separate root directories is still recommended.

Directory structure (Songdo dataset — non-prescriptive example):
  RAW/
  └── <ISO8601_date>/       # e.g. 2022-10-04
      └── D<drone_id>/      # e.g. D1, D2
          └── <session>/    # e.g. AM1, AM2, PM1, PM2
              ├── DJI_0001.MP4
              ├── DJI_0001.SRT
              ├── DJI_0002.MP4
              ├── DJI_0002.SRT
              └── ...

  PROCESSED/
  └── <ISO8601_date>/
      └── D<drone_id>/
          └── <session>/
              ├── 0_merged.mp4
              ├── 0_merged.srt
              └── 0_merged.txt  ← cut specification (created manually by the user)
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from geotrax.utils.file_utils import atomic_output, is_sidecar_file
from geotrax.utils.flight_log import (
    DEFAULT_JUMP_MS,
    ClipLog,
    align_clips,
    clock_jumps,
    probe_video,
    read_srt,
    write_srt,
)
from geotrax.utils.logging_utils import setup_logger


def _is_input_video(path: Path, video_ext: str, output_stem: str) -> bool:
    """Return True for a per-flight video file.

    Merged outputs (<output_stem>.*) and the hidden temporary file of a merge that was killed are not, nor
    are the '._*' files that macOS writes on some drives, such as the exFAT card of a drone.
    """
    is_merged = path.stem == output_stem or path.name.startswith(f'.{output_stem}.')
    return path.is_file() and path.suffix.lower() == video_ext.lower() and not is_merged and not is_sidecar_file(path)


def find_session_dirs(source_dir: Path, video_ext: str, output_stem: str, logger: logging.Logger) -> list[Path]:
    """Recursively find all directories that directly contain at least one per-flight video file."""
    session_dirs = sorted({p.parent for p in source_dir.rglob('*') if _is_input_video(p, video_ext, output_stem)})
    logger.info(f"Found {len(session_dirs)} session director{'y' if len(session_dirs) == 1 else 'ies'} under '{source_dir}'.")
    return session_dirs


def find_video_srt_pairs(
    session_dir: Path,
    video_ext: str,
    output_stem: str,
    logger: logging.Logger,
) -> list[tuple[Path, Path | None]]:
    """Scan session_dir for per-flight video files (sorted by name), validate them, and find companion SRTs."""
    video_files = sorted(p for p in session_dir.iterdir() if _is_input_video(p, video_ext, output_stem))

    if not video_files:
        logger.error(f"No '{video_ext}' files found in '{session_dir}'.")
        return []

    pairs = []
    for video in video_files:
        if not _is_valid_video(video, logger):
            logger.warning(f"Skipping corrupted or unreadable video: '{video.name}'.")
            continue
        srt = _find_companion_srt(video, logger)
        pairs.append((video, srt))

    return pairs


def _is_valid_video(video_path: Path, logger: logging.Logger) -> bool:
    """Return True if ffprobe reports no errors for the video file."""
    result = subprocess.run(
        ['ffprobe', '-v', 'error', str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        logger.error(
            f"ffprobe error for '{video_path.name}': "
            f"{result.stdout.decode(errors='replace').strip()}"
        )
        return False
    return True


def _find_companion_srt(video: Path, logger: logging.Logger) -> Path | None:
    """Return the SRT companion for a video (tries lower- and upper-case extensions).

    Some DJI drones append '_trimmed' to the last video file in a series
    (e.g. DJI_0212_trimmed.mp4) while the companion SRT retains the base stem
    (DJI_0212.SRT). Both the exact stem and the de-trimmed base stem are tried.
    """
    stems_to_try = [video.stem]
    if video.stem.lower().endswith('_trimmed'):
        stems_to_try.append(video.stem[:-len('_trimmed')])

    for stem in stems_to_try:
        for ext in ('.srt', '.SRT'):
            candidate = video.with_name(stem + ext)
            if candidate.exists():
                if candidate.stat().st_size == 0:
                    logger.warning(f"'{candidate.name}' is empty; skipping SRT for this flight.")
                    return None
                if stem != video.stem:
                    logger.info(f"Using '{candidate.name}' as SRT companion for '{video.name}' (base stem match).")
                return candidate

    logger.warning(f"No SRT companion found for '{video.name}'; this flight will be excluded from the SRT merge.")
    return None


def merge_videos(
    video_files: list[Path],
    output_path: Path,
    overwrite: bool,
    dry_run: bool,
    logger: logging.Logger,
) -> bool:
    """Concatenate video_files into output_path using ffmpeg stream-copy.

    The video is written under a temporary name first: a partial file left by a failed merge would be
    taken for a finished one by the next run, and an earlier merge is only replaced by a complete one.
    """
    if output_path.exists() and not overwrite:
        logger.info(f"Merged video already exists at '{output_path}'; skipping (use --overwrite to force).")
        return True

    logger.info(f"Merging {len(video_files)} video file(s) into '{output_path.name}':")
    for video in video_files:
        logger.info(f"  + {video.name}")

    if dry_run:
        logger.info(f"[dry-run] Would write merged video to '{output_path}'.")
        return True

    unsafe = [video for video in video_files if '\n' in str(video) or '\r' in str(video)]
    if unsafe:
        logger.error(f"Cannot merge: a line break in the path of {', '.join(repr(str(v)) for v in unsafe)} would end the concat entry.")
        return False

    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        manifest_path = Path(f.name)
        for video in video_files:
            f.write(f"file {_concat_quote(video)}\n")

    try:
        with atomic_output(output_path, keep_suffix=True) as tmp_path:
            subprocess.run([
                'ffmpeg', '-loglevel', 'error', '-y',
                '-f', 'concat', '-safe', '0',
                '-i', str(manifest_path),
                '-codec', 'copy',
                str(tmp_path),
            ], check=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg failed (exit code {e.returncode}) while merging video.")
        return False
    finally:
        manifest_path.unlink(missing_ok=True)

    logger.notice(f"Merged video saved to '{output_path}'.")
    return True


def _concat_quote(path: Path) -> str:
    """Quote a path for an ffmpeg concat list: single quotes, with each literal quote written as '\\''.

    Without this, an apostrophe anywhere in the path (e.g. a volume named "Robert's SSD") ends the
    quoted string early and the whole merge fails.
    """
    return "'" + str(path).replace("'", "'\\''") + "'"


def merge_srt_files(
    pairs: list[tuple[Path, Path | None]],
    output_path: Path,
    overwrite: bool,
    dry_run: bool,
    jump_ms: float,
    logger: logging.Logger,
) -> bool:
    """Merge the clips' SRT flight logs into one log with exactly one entry per merged video frame.

    Each clip's frames are counted with ffprobe, its log is checked against them, and the frames it
    did not log (always its last one) get placeholder entries (see geotrax.utils.flight_log), so that
    entry n of the merged log belongs to frame n of the merged video. Every jump of the drone's
    clock in the flight is reported with its merged frame, clip and size.
    """
    if output_path.exists() and not overwrite:
        logger.info(f"Merged SRT already exists at '{output_path}'; skipping (use --overwrite to force).")
        return True

    logger.info(f"Merging the flight logs of {len(pairs)} clip(s) into '{output_path.name}':")
    clips = []
    for video, srt in pairs:
        try:
            frames, fps = probe_video(video)
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            logger.error(f"Cannot count the frames of '{video.name}' ({e}); the merged SRT is not written.")
            return False
        entries, incomplete = read_srt(srt) if srt is not None else ([], 0)
        source = f'from {srt.name}' if srt is not None else '(no log)'
        logger.info(f"  + {video.name}: {frames} frames, {len(entries)} log entries {source}")
        clips.append(ClipLog(video.name, frames, fps, entries, incomplete))

    try:
        entries = align_clips(clips, logger, jump_ms)
    except ValueError as e:
        logger.error(f"No SRT blocks could be merged: {e}.")
        return False

    rates = [clip.fps for clip in clips for _ in range(clip.frames)]
    starts = np.cumsum([0] + [clip.frames for clip in clips])
    for jump in clock_jumps(entries, rates, jump_ms):
        clip = clips[int(np.searchsorted(starts, jump.frame - 1, side='right')) - 1]
        logger.warning(f"Clock jump of {jump.size_ms / 1000:+.3f} s at merged frame {jump.frame} ('{clip.name}'): "
                       f"{jump.before:%H:%M:%S.%f} -> {jump.after:%H:%M:%S.%f}. Every later time of the flight is on "
                       "the clock after the jump.")
    placeholders = sum(entry.kind == 'unlogged' for entry in entries)
    logger.info(f"Merged log: {len(entries)} entries for {len(entries)} frames, {placeholders} placeholder(s).")

    if dry_run:
        logger.info(f"[dry-run] Would write merged SRT ({len(entries)} entries) to '{output_path}'.")
        return True

    write_srt(entries, rates, output_path)
    logger.notice(f"Merged SRT saved to '{output_path}'.")
    return True


def parse_cli_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Merge per-flight DJI videos and SRT flight logs into one merged file per session.'
    )
    parser.add_argument('source_dir', type=Path, help='Root directory to search recursively for per-flight video files.')
    parser.add_argument('--output-dir', '-od', type=Path, default=None, help='Root directory for merged output files; subdirectory structure under <source_dir> is mirrored (default: <source_dir>).')
    parser.add_argument('--output-stem', '-os', type=str, default='0_merged', help="Stem for merged output filenames (default: '0_merged').")
    parser.add_argument('--video-ext', '-ve', type=str, default='.MP4', help="Video file extension to search for, including the leading dot (default: '.MP4'). Case-insensitive.")
    parser.add_argument('--jump-ms', '-jm', type=float, default=DEFAULT_JUMP_MS,
                        help='Report a step of the drone clock between two consecutive logged frames below 0 or '
                             f'above this many milliseconds as a clock jump (default: {DEFAULT_JUMP_MS:g}).')
    parser.add_argument('--overwrite', '-ow', action='store_true', help='Overwrite existing merged output files (default: skip).')
    parser.add_argument('--dry-run', '-dr', action='store_true', help='Simulate merging without writing any files (default: off).')
    parser.add_argument('--log-path', '-lp', type=Path, default=None, help='Where to write logs: a directory or a full file path; defaults to a platform-specific log directory.')
    parser.add_argument('--quiet', '-q', action='store_true', help='Reduce console verbosity to important messages only (default: show INFO-level detail).')
    return parser.parse_args()


def main() -> None:
    """Command-line entry point."""
    args = parse_cli_args()
    logger = setup_logger(Path(__file__).stem, verbose=not args.quiet, log_path=args.log_path)

    source_dir = args.source_dir.resolve()
    if not source_dir.is_dir():
        logger.error(f"'{source_dir}' is not a directory.")
        return

    output_root = (args.output_dir or source_dir).resolve()

    session_dirs = find_session_dirs(source_dir, args.video_ext, args.output_stem, logger)
    if not session_dirs:
        logger.error(f"No '{args.video_ext}' files found under '{source_dir}'.")
        return

    ext_lower = args.video_ext.lstrip('.').lower()

    failed = []
    for session_dir in session_dirs:
        rel = session_dir.relative_to(source_dir)
        out_dir = output_root / rel
        logger.info(f"--- Session: '{session_dir}' ---")

        pairs = find_video_srt_pairs(session_dir, args.video_ext, args.output_stem, logger)
        if not pairs:
            logger.warning(f"No valid video files in '{session_dir}'; skipping.")
            continue

        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)

        output_video = out_dir / f'{args.output_stem}.{ext_lower}'
        output_srt = out_dir / f'{args.output_stem}.srt'

        video_files = [v for v, _ in pairs]
        merged = merge_videos(video_files, output_video, args.overwrite, args.dry_run, logger)

        if any(srt is not None for _, srt in pairs):
            merged = merge_srt_files(pairs, output_srt, args.overwrite, args.dry_run, args.jump_ms, logger) and merged
        else:
            logger.warning("No SRT flight logs found in this session; only the video will be merged.")
        if not merged:
            failed.append(session_dir)

    if failed:
        listed = '\n  '.join(str(session_dir) for session_dir in failed)
        logger.error(f"{len(failed)} session(s) could not be merged completely:\n  {listed}")
        sys.exit(1)


if __name__ == '__main__':
    main()
