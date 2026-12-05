# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the DJI SRT flight-log helpers shared by the merge and cut tools."""

import importlib.util
import logging
from datetime import datetime, timedelta
from fractions import Fraction

import pytest

from geotrax.utils.flight_log import (
    UNLOGGED,
    ClipLog,
    ClockJump,
    align_clips,
    clock_jumps,
    parse_srt,
    parse_time,
    read_srt,
    write_srt,
)

logger = logging.getLogger(__name__)
FPS = Fraction(30000, 1001)
PERIOD = timedelta(milliseconds=1001 / 30)
START = datetime(2022, 10, 7, 17, 52, 13, 500000)


def _ms(time: datetime) -> datetime:
    """*time* truncated to the millisecond, as a milliseconds-only log writes it."""
    return time.replace(microsecond=time.microsecond // 1000 * 1000)


def _block(n: int, time: datetime, color: str = 'default', lat: float = 37.38892) -> str:
    """One Mavic 3 style SRT block (milliseconds-only clock)."""
    stamp = time.strftime('%Y-%m-%d %H:%M:%S') + f'.{time.microsecond // 1000:03d}'
    return (f'{n}\n00:00:00,000 --> 00:00:00,033\n<font size="28">FrameCnt: {n}, DiffTime: 33ms\n{stamp}\n'
            f'[iso: 270] [shutter: 1/100.0] [color_md : {color}] [latitude: {lat}] [longitude: 126.66295] '
            f'[rel_alt: 146.000 abs_alt: 94.465] </font>\n')


def _log(n: int, start: datetime = START, color: str = 'default', step: timedelta = PERIOD) -> str:
    return '\n'.join(_block(i + 1, start + i * step, color) for i in range(n))


def _clip(name: str, frames: int, entries: int, start: datetime = START, color: str = 'default') -> ClipLog:
    parsed, incomplete = parse_srt(_log(entries, start, color))
    return ClipLog(name, frames, FPS, parsed, incomplete)


# --- parsing -----------------------------------------------------------------------------------

def test_parse_time_reads_both_dji_layouts():
    assert parse_time('2022-10-07 17:52:13.500') == datetime(2022, 10, 7, 17, 52, 13, 500000)
    assert parse_time('2023-01-21 15:05:41,512,074') == datetime(2023, 1, 21, 15, 5, 41, 512074)
    assert parse_time('no time here') is None


def test_parse_srt_reads_the_microsecond_layout_with_a_closing_font_line():
    text = ('1\n00:00:00,000 --> 00:00:00,033\n<font size="36">SrtCnt : 1, DiffTime : 33ms\n'
            '2023-01-21 15:05:41,512,074\n[iso : 100] [color_md : default] [latitude: 0.394023] \n</font>\n')
    (entry,), incomplete = parse_srt(text)
    assert incomplete == 0
    assert entry.time == datetime(2023, 1, 21, 15, 5, 41, 512074)
    assert entry.kind == 'log'
    assert entry.timestamp_text == '2023-01-21 15:05:41,512,074'
    assert entry.fields_line.startswith('[iso : 100]')


def test_parse_srt_leaves_out_an_entry_cut_off_midway():
    text = _log(3) + '\n4\n00:00:00,100 --> 00:00:00,133\n<font size="28">FrameCnt: 4, DiffTime: 33ms\n'
    entries, incomplete = parse_srt(text)
    assert len(entries) == 3
    assert incomplete == 1


def test_parse_srt_recognises_copied_and_unlogged_entries():
    entries, _ = parse_srt(_block(1, START, 'COPIED') + '\n' + _block(2, START, UNLOGGED))
    assert [e.kind for e in entries] == ['copied', 'unlogged']


# --- alignment ---------------------------------------------------------------------------------

def test_align_clips_gives_every_clip_its_own_entries_and_fills_the_last_frame():
    """A DJI clip logs one frame fewer than it has; the old merge shifted the next clip by one frame."""
    second = START + 5 * PERIOD
    entries = align_clips([_clip('A.MP4', 5, 4), _clip('B.MP4', 5, 4, start=second)], logger)
    assert len(entries) == 10
    assert [e.kind for e in entries] == ['log'] * 4 + ['unlogged'] + ['log'] * 4 + ['unlogged']
    assert entries[5].time == _ms(second)  # frame 1 of clip B carries B's first entry, not A's last
    placeholder = entries[4]
    assert placeholder.color_md == UNLOGGED
    assert abs((placeholder.time - (START + 4 * PERIOD)).total_seconds()) < 0.0006  # counted on, ms precision
    assert '37.38892' in placeholder.content  # position of the frame it is counted from


def test_align_clips_does_not_warn_about_conforming_clips(caplog):
    with caplog.at_level(logging.WARNING):
        align_clips([_clip('A.MP4', 5, 4)], logger)
    assert not caplog.records


def test_align_clips_uses_the_first_entries_of_a_trimmed_clip(caplog):
    with caplog.at_level(logging.WARNING):
        entries = align_clips([_clip('A_trimmed.MP4', 3, 10)], logger)
    assert len(entries) == 3 and all(e.kind == 'log' for e in entries)
    assert 'trimmed' in caplog.text


def test_align_clips_retimes_a_copied_log_from_the_previous_clip(caplog):
    copied = _clip('B.MP4', 4, 3, start=START + 2 * PERIOD, color='COPIED')
    for entry in copied.entries:
        entry.time = START + 2 * PERIOD
    with caplog.at_level(logging.WARNING):
        entries = align_clips([_clip('A.MP4', 5, 4), copied], logger)
    assert [e.kind for e in entries[5:]] == ['copied'] * 3 + ['unlogged']
    for i in range(5, 9):
        assert abs((entries[i].time - (START + i * PERIOD)).total_seconds()) < 0.0006
    assert 'COPIED' in caplog.text


def test_align_clips_fills_a_missing_log_and_flags_a_pause_after_it(caplog):
    late = START + 9 * PERIOD + timedelta(seconds=5)
    clips = [_clip('A.MP4', 5, 4), ClipLog('B.MP4', 4, FPS), _clip('C.MP4', 3, 2, start=late)]
    with caplog.at_level(logging.WARNING):
        entries = align_clips(clips, logger)
    assert len(entries) == 12
    assert [e.kind for e in entries[4:9]] == ['unlogged'] * 5
    assert entries[9].time == _ms(late)
    assert 'no flight log' in caplog.text
    assert 'approximate' in caplog.text


def test_align_clips_counts_back_when_the_first_clip_has_no_log():
    entries = align_clips([ClipLog('A.MP4', 2, FPS), _clip('B.MP4', 3, 2, start=START)], logger)
    assert entries[0].kind == 'unlogged'
    assert abs((entries[0].time - (START - 2 * PERIOD)).total_seconds()) < 0.0006


def test_align_clips_needs_one_logged_entry():
    with pytest.raises(ValueError):
        align_clips([ClipLog('A.MP4', 3, FPS)], logger)


# --- clock jumps -------------------------------------------------------------------------------

def test_clock_jumps_finds_a_jump_inside_a_clip():
    text = _log(3) + '\n' + '\n'.join(_block(4 + i, START + timedelta(seconds=4.25) + i * PERIOD) for i in range(2))
    entries, _ = parse_srt(text)
    (jump,) = clock_jumps(entries, FPS)
    assert jump.frame == 4
    assert jump.size_ms == pytest.approx(4250 - 3 * 1001 / 30, abs=1.5)  # the step minus one frame period


def test_clock_jumps_finds_a_backward_jump():
    entries, _ = parse_srt(_block(1, START) + '\n' + _block(2, START - timedelta(seconds=5)))
    assert clock_jumps(entries, FPS)[0].size_ms < -5000


def test_clock_jumps_ignores_normal_steps_and_clip_boundaries():
    """The step across a clip boundary (where a recording may pause) is broken by the placeholder."""
    second = START + timedelta(minutes=3)
    entries = align_clips([_clip('A.MP4', 5, 4), _clip('B.MP4', 5, 4, start=second)], logger)
    assert clock_jumps(entries, FPS) == []


# --- writing -----------------------------------------------------------------------------------

def test_write_srt_numbers_and_times_one_entry_per_frame(tmp_path):
    entries = align_clips([_clip('A.MP4', 5, 4), _clip('B.MP4', 5, 4, start=START + 5 * PERIOD)], logger)
    path = tmp_path / '0_merged.srt'
    write_srt(entries, FPS, path)
    reread, incomplete = read_srt(path)
    assert incomplete == 0
    assert len(reread) == 10
    assert [e.kind for e in reread] == [e.kind for e in entries]
    assert [e.time for e in reread] == [e.time for e in entries]
    text = path.read_text()
    assert 'FrameCnt: 10,' in text and '\n10\n00:00:00,300 --> 00:00:00,333\n' in text


# --- the cut tool's report of jumps around a cut -------------------------------------------------

def _cut_tool():
    path = __import__('pathlib').Path(__file__).resolve().parents[1] / 'tools' / 'cut_merged_videos_and_logs.py'
    spec = importlib.util.spec_from_file_location('cut_merged_videos_and_logs', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(('frame', 'expected'), [
    (10, 'follows'),      # the cut's first frame is already on the new clock
    (11, 'inside'),
    (20, None),           # cut_end is the first frame after the cut
])
def test_report_jumps_places_a_jump_by_the_first_frame_on_the_new_clock(caplog, frame, expected):
    jump = ClockJump(frame, 1000.0, START, START + timedelta(seconds=1))
    with caplog.at_level(logging.WARNING):
        _cut_tool().report_jumps('A', 10, 20, [jump], logger)
    if expected is None:
        assert not caplog.records
    else:
        (record,) = caplog.records
        assert expected in record.getMessage()
