# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""DJI SRT flight logs: parsing, frame alignment across clips, and clock-jump detection.

Shared by `tools/merge_videos_and_logs.py` and `tools/cut_merged_videos_and_logs.py`.

The convention. A drone splits one recording into video clips and writes one SRT log per clip, with
one entry per frame. Entry n of a clip's log (counted from 1) belongs to the clip's video frame n: its
time code is that frame's. A DJI clip has one frame more than its log has entries, so the clip's last
frame is unlogged. A merged log therefore holds one entry per frame of the merged video only when each
clip's unlogged frames are filled in; otherwise the entries of the k-th clip (k = 0, 1, ...) sit k
entries early, and every frame of that clip takes the time, position and camera settings of the frame
k later.

`align_clips` fills them in. A frame without an entry of its own gets a placeholder entry, marked
`color_md: unlogged`, whose time is counted on at the video's frame rate from the last logged frame
before it (or back from the first one after it, at the start of a flight), with the position and camera
settings of that entry. Entries a drone wrote as copies of one entry where the real log was missing
(`color_md: COPIED`) keep their marker and are re-timed the same way. A log cut off within its last
entry loses that entry, and the frames it no longer covers are filled in like the others.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

UNLOGGED = 'unlogged'
"""`color_md` value of a placeholder entry written for a frame the drone did not log."""

COPIED = 'COPIED'
"""`color_md` value DJI writes into a log made of copies of one entry, where the real log was missing."""

DEFAULT_JUMP_MS = 100.0
"""Default clock-jump threshold: a step of the drone's clock above this between two consecutive frames."""

_COUNTER_RE = re.compile(r'((?:FrameCnt|SrtCnt)\s*:\s*)(\d+)')
_TIME_RE = re.compile(r'(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):(\d{2})([.,])(\d{3})(?:([.,])(\d{3}))?')
_COLOR_RE = re.compile(r'(\[\s*color_md\s*:\s*)([^\],\s]+)', re.IGNORECASE)
_TIMING_RE = re.compile(r'\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}')


@dataclass
class SrtEntry:
    """One entry of a flight log.

    Attributes:
        content: The entry's text after the timing line, as written (counter, time and field lines).
        time: The drone's clock time of the entry.
        kind: `'log'` for an entry the drone logged for this frame, `'copied'` for a `COPIED` entry,
            `'unlogged'` for a placeholder.
    """

    content: str
    time: datetime
    kind: str = 'log'

    @property
    def color_md(self) -> str | None:
        """The entry's `color_md` value, or `None` when it has none."""
        match = _COLOR_RE.search(self.content)
        return match.group(2) if match else None

    @property
    def timestamp_text(self) -> str:
        """The drone's clock time as written in the entry, e.g. `2022-10-07 17:52:13.500`."""
        return _TIME_RE.search(self.content).group(0)

    @property
    def fields_line(self) -> str:
        """The bracketed telemetry fields (`[iso : 100] [latitude: ...] ...`), joined into one line."""
        return ' '.join(line.strip() for line in self.content.splitlines() if '[' in line)


@dataclass
class ClipLog:
    """A video clip with its flight log, in recording order.

    Attributes:
        name: The clip's file name, for messages.
        frames: The clip's video frame count.
        fps: The clip's frame rate.
        entries: The complete entries of its log; empty when it has none.
        incomplete: Blocks dropped from the log because they were cut off or unreadable.
    """

    name: str
    frames: int
    fps: Fraction
    entries: list[SrtEntry] = field(default_factory=list)
    incomplete: int = 0


@dataclass
class ClockJump:
    """A jump of the drone's clock between two logged frames.

    Attributes:
        frame: The merged frame after the jump, counted from 1 like the merged log's entries.
        size_ms: The step of the clock minus the time the frames between them take.
        before: The clock time of the logged frame before the jump.
        after: The clock time at the jump.
    """

    frame: int
    size_ms: float
    before: datetime
    after: datetime


def parse_time(content: str) -> datetime | None:
    """Return the drone clock time written in an entry, or `None` when it has none.

    Both layouts DJI drones write are read: `2022-10-07 17:52:13.500` (milliseconds) and
    `2023-01-21 15:05:41,512,074` (milliseconds and microseconds).

    Args:
        content: The entry's text.

    Returns:
        The time, with microseconds where the log has them.
    """
    match = _TIME_RE.search(content)
    if not match:
        return None
    date, h, m, s, _, ms, _, us = match.groups()
    micro = int(ms) * 1000 + (int(us) if us else 0)
    return datetime.strptime(f'{date} {h}:{m}:{s}', '%Y-%m-%d %H:%M:%S').replace(microsecond=micro)


def _format_time(content: str, time: datetime) -> tuple[str, datetime]:
    """Rewrite the clock time in *content* in the layout it is written in; return it and the time written.

    A layout with milliseconds only gets the time rounded to the millisecond, and the rounded time is
    returned, so that the entry's `time` matches its text when the log is read back.
    """
    match = _TIME_RE.search(content)
    sep1, sep2, with_us = match.group(5), match.group(7), match.group(8) is not None
    if not with_us:
        time = time.replace(microsecond=0) + timedelta(milliseconds=round(time.microsecond / 1000))
    ms, micro = divmod(time.microsecond, 1000)
    text = time.strftime('%Y-%m-%d %H:%M:%S') + f'{sep1}{ms:03d}' + (f'{sep2}{micro:03d}' if with_us else '')
    return content[:match.start()] + text + content[match.end():], time


def _set_color_md(content: str, value: str) -> str:
    """Set the entry's `color_md` field to *value*, adding the field to its last bracketed line if absent."""
    if _COLOR_RE.search(content):
        return _COLOR_RE.sub(lambda m: m.group(1) + value, content, count=1)
    lines = content.splitlines()
    last = max(i for i, line in enumerate(lines) if '[' in line)
    lines[last] = lines[last].rstrip() + f' [color_md : {value}]'
    return '\n'.join(lines)


def _set_counter(content: str, number: int) -> str:
    """Set the entry's `FrameCnt`/`SrtCnt` counter to *number*."""
    return _COUNTER_RE.sub(lambda m: m.group(1) + str(number), content, count=1)


def parse_srt(text: str) -> tuple[list[SrtEntry], int]:
    """Parse the text of an SRT flight log into its complete entries.

    An entry is complete when it has a frame counter, a clock time and a bracketed field line. A
    block that lacks any of them, such as the last entry of a log the drone stopped writing midway,
    is left out and counted.

    Args:
        text: The log's text.

    Returns:
        The complete entries in order, and the number of incomplete blocks left out.
    """
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    entries, incomplete = [], 0
    for raw in re.split(r'\n\s*\n', text.strip()):
        lines = raw.strip().splitlines()
        if not lines:
            continue
        timing = next((i for i, line in enumerate(lines[:3]) if _TIMING_RE.search(line)), None)
        content = '\n'.join(lines[timing + 1:]) if timing is not None else ''
        time = parse_time(content)
        if timing is None or time is None or not _COUNTER_RE.search(content) or '[' not in content:
            incomplete += 1
            continue
        color = _COLOR_RE.search(content)
        value = color.group(2) if color else ''
        kind = 'copied' if value.upper() == COPIED else 'unlogged' if value.lower() == UNLOGGED else 'log'
        entries.append(SrtEntry(content, time, kind))
    return entries, incomplete


def read_srt(path: Path) -> tuple[list[SrtEntry], int]:
    """Read and parse an SRT flight log; see [`parse_srt`][geotrax.utils.flight_log.parse_srt]."""
    return parse_srt(Path(path).read_text(encoding='utf-8', errors='replace'))


def probe_video(path: Path) -> tuple[int, Fraction]:
    """Return a video's frame count and frame rate, read with ffprobe.

    The count is the stream's `nb_frames` from the container, or, where the container does not
    record it, the number of video packets ffprobe counts.

    Args:
        path: Video file; `ffprobe` must be on the `PATH`.

    Returns:
        The frame count and the frame rate.

    Raises:
        subprocess.CalledProcessError: ffprobe failed.
        ValueError: ffprobe reported no frame count or frame rate.
    """
    def probe(*extra: str) -> dict:
        cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', *extra, '-of', 'json', str(path)]
        out = subprocess.check_output(cmd, text=True)
        streams = json.loads(out).get('streams') or [{}]
        return streams[0]

    stream = probe('-show_entries', 'stream=nb_frames,r_frame_rate')
    fps = Fraction(stream.get('r_frame_rate', '0/1'))
    frames = stream.get('nb_frames')
    if not str(frames or '').isdigit():
        frames = probe('-count_packets', '-show_entries', 'stream=nb_read_packets').get('nb_read_packets')
    if not str(frames or '').isdigit() or fps <= 0:
        raise ValueError(f"ffprobe reported no frame count or frame rate for '{path}'")
    return int(frames), fps


def check_clip(clip: ClipLog, logger: logging.Logger) -> None:
    """Report a clip whose log does not hold one entry fewer than the clip has frames.

    Args:
        clip: The clip and its log.
        logger: Receives a warning for every departure from the convention.
    """
    m, n = len(clip.entries), clip.frames
    if clip.incomplete:
        logger.warning(f"'{clip.name}': {clip.incomplete} incomplete log entr{'y' if clip.incomplete == 1 else 'ies'} "
                       "left out (a log the drone stopped writing midway); the frames they covered are filled in.")
    if not m:
        logger.warning(f"'{clip.name}' has no flight log; its {n} frames get placeholder entries ('{UNLOGGED}') "
                       "counted on at the frame rate, with the position of the nearest logged frame.")
    elif m > n:
        logger.warning(f"'{clip.name}' has {n} frames but {m} log entries; the first {n} are used and the rest "
                       "left out (e.g. a clip trimmed after recording, which keeps the log of the whole clip). Check "
                       "that the trim removed the end of the clip, not its start.")
    elif m != n - 1:
        logger.warning(f"'{clip.name}' has {n} frames but {m} log entries, not one fewer as DJI clips do; "
                       f"its last {n - m} frame(s) get placeholder entries.")
    copied = sum(entry.kind == 'copied' for entry in clip.entries[:n])
    if copied:
        noun = 'entry is' if copied == 1 else 'entries are'
        logger.warning(f"'{clip.name}': {copied} log {noun} marked {COPIED} (copies of one entry, written where the "
                       "real log was missing); their times are counted on at the frame rate from the last logged "
                       "frame.")


def align_clips(clips: list[ClipLog], logger: logging.Logger, jump_ms: float = DEFAULT_JUMP_MS) -> list[SrtEntry]:
    """Return one flight-log entry per frame of the clips merged in order.

    Each clip contributes its own entries for its frames, and a placeholder for every frame it did not
    log; placeholder and `COPIED` entries are re-timed from the nearest logged frame (see the module
    docstring). Where such a run of frames is counted on across a clip boundary, the time it predicts
    for the next logged frame is compared with that frame's own time, and a difference above
    *jump_ms* is reported: the recording was paused there, or the clock jumped, so the counted-on
    times are approximate.

    Args:
        clips: The clips in merge order, with their logs.
        logger: Receives the departures from the convention and the approximate runs.
        jump_ms: Threshold for reporting a mismatch of counted-on times, in milliseconds.

    Returns:
        One entry per merged frame, in order. Logged entries keep their content verbatim.

    Raises:
        ValueError: No clip has a logged entry to count from.
    """
    entries, offsets, clip_of = [], [0.0], []
    for k, clip in enumerate(clips):
        check_clip(clip, logger)
        own = clip.entries[:clip.frames]
        entries += own + [None] * (clip.frames - len(own))
        period = 1000 / float(clip.fps)
        offsets += [offsets[-1] + period * (i + 1) for i in range(clip.frames)]
        clip_of += [k] * clip.frames
    logged = [i for i, entry in enumerate(entries) if entry is not None and entry.kind == 'log']
    if not logged:
        raise ValueError('no clip has a logged entry to count the frame times from')

    out, previous, following = [], None, iter(logged)
    upcoming = next(following, None)
    for i, entry in enumerate(entries):
        if upcoming is not None and i == upcoming:
            previous, upcoming = i, next(following, None)
            out.append(entry)
            continue
        anchor = previous if previous is not None else upcoming
        time = entries[anchor].time + timedelta(milliseconds=offsets[i] - offsets[anchor])
        if entry is None:
            content, time = _format_time(_set_color_md(entries[anchor].content, UNLOGGED), time)
            out.append(SrtEntry(content, time, 'unlogged'))
        else:
            content, time = _format_time(entry.content, time)
            out.append(SrtEntry(content, time, entry.kind))

    for p, q in zip(logged, logged[1:], strict=False):
        if q - p > 1 and clip_of[p] != clip_of[q - 1]:
            predicted = entries[p].time + timedelta(milliseconds=offsets[q] - offsets[p])
            gap_ms = (entries[q].time - predicted).total_seconds() * 1000
            if abs(gap_ms) > jump_ms:
                names = ', '.join(clips[k].name for k in sorted(set(clip_of[p + 1:q])))
                logger.warning(f"Frames {p + 2}-{q} ({names}) are counted on from frame {p + 1}, and the next "
                               f"logged frame is {gap_ms / 1000:+.3f} s off that count (a recording pause or a clock "
                               "jump between them); their times are approximate.")
    return out


def clock_jumps(entries: list[SrtEntry], fps: Fraction | list[Fraction],
                jump_ms: float = DEFAULT_JUMP_MS) -> list[ClockJump]:
    """Find the jumps of the drone's clock in a merged flight log.

    Consecutive frames that both carry an entry the drone logged are compared: a step of the clock
    below zero or above *jump_ms* is a jump, sized as the step minus one frame period. Frames with a
    placeholder or `COPIED` entry break the comparison, and since every clip ends with a placeholder,
    the steps between clips, where a recording may also have been paused, are not counted.

    Args:
        entries: One entry per merged frame, as `align_clips` returns them or a merged log holds them.
        fps: The merged video's frame rate, or the rate of every frame.
        jump_ms: Threshold in milliseconds.

    Returns:
        The jumps in frame order.
    """
    rates = [fps] * len(entries) if isinstance(fps, Fraction) else fps
    jumps = []
    for i in range(1, len(entries)):
        a, b = entries[i - 1], entries[i]
        if a.kind != 'log' or b.kind != 'log':
            continue
        step = (b.time - a.time).total_seconds() * 1000
        if step < 0 or step > jump_ms:
            jumps.append(ClockJump(i + 1, step - 1000 / float(rates[i - 1]), a.time, b.time))
    return jumps


def write_srt(entries: list[SrtEntry], fps_per_frame: list[Fraction] | Fraction, path: Path) -> None:
    """Write entries as an SRT log, one per frame: numbered from 1, timed by frame, counters renumbered.

    Args:
        entries: One entry per frame.
        fps_per_frame: The frame rate of every frame, or one rate for all.
        path: Output file.
    """
    rates = [fps_per_frame] * len(entries) if isinstance(fps_per_frame, Fraction) else fps_per_frame
    parts, start = [], Fraction(0)
    for i, (entry, fps) in enumerate(zip(entries, rates, strict=True), start=1):
        end = start + Fraction(1000) / fps
        parts.append(f'{i}\n{_srt_timecode(start)} --> {_srt_timecode(end)}\n{_set_counter(entry.content, i)}\n')
        start = end
    Path(path).write_text('\n'.join(parts), encoding='utf-8')


def _srt_timecode(ms: Fraction) -> str:
    """Format milliseconds as an SRT time code `HH:MM:SS,mmm`."""
    total = int(ms)
    h, rem = divmod(total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, msec = divmod(rem, 1_000)
    return f'{h:02d}:{m:02d}:{s:02d},{msec:03d}'

