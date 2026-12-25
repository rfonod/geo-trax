# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for file utilities."""

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from geotrax.utils.file_utils import (
    build_result_path,
    check_if_results_exist,
    convert_to_serializable,
    detect_delimiter,
    determine_location_id,
    determine_suffix_and_fourcc,
    find_flight_log,
    get_ortho_folder,
    get_output_dir,
    is_tracks_file,
    result_is_flight_log,
    get_video_frame_rate,
    no_vehicles_detected,
    output_folder_exclusion,
    read_recorded_stab_anchor,
)


@pytest.mark.parametrize(
    'content, expected',
    [
        ('1,2,3\n4,5,6\n', ','),
        ('1 2 3\n4 5 6\n', ' '),
        ('1\t2\t3\n4\t5\t6\n', '\t'),
    ],
)
def test_detect_delimiter(tmp_path, content, expected):
    filepath = tmp_path / 'results.txt'
    filepath.write_text(content)
    assert detect_delimiter(filepath) == expected


def test_check_if_results_exist(tmp_path):
    video = tmp_path / 'video.mp4'
    results = tmp_path / 'results'
    results.mkdir()

    exists, path = check_if_results_exist(video, 'processed')
    assert not exists and path == results / 'video.txt'

    (results / 'video.txt').touch()
    exists, _ = check_if_results_exist(video, 'processed')
    assert exists

    exists, path = check_if_results_exist(video, 'visualized', viz_mode=1, ext='mp4')
    assert not exists and path == results / 'video_mode_1.mp4'


@pytest.mark.parametrize(
    'filename, expected',
    [
        ('A1.mp4', 'A'),
        ('2025-01-01_A_PM1.mp4', 'A'),
        ('A1_AV.csv', 'A'),
        ('BC12_xyz.txt', 'BC'),
    ],
)
def test_determine_location_id(filename, expected):
    assert determine_location_id(Path(filename)) == expected


def test_determine_location_id_without_alpha_exits():
    with pytest.raises(SystemExit):
        determine_location_id(Path('123.mp4'))


def test_convert_to_serializable():
    src = Path('/tmp/v.mp4')
    args = argparse.Namespace(source=src, conf=0.5)
    result = convert_to_serializable({'args': args, 'paths': [Path('a'), Path('b')]})
    assert result == {
        'args': {'source': str(src), 'conf': 0.5},
        'paths': ['a', 'b'],
    }


def test_determine_suffix_and_fourcc():
    suffix, fourcc = determine_suffix_and_fourcc()
    assert suffix in {'mp4', 'avi'}
    assert isinstance(fourcc, str) and len(fourcc) == 4


def test_get_video_frame_rate(tmp_path):
    video = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 12.5, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    assert get_video_frame_rate(video) == pytest.approx(12.5)


def test_get_video_frame_rate_of_an_unreadable_video_is_zero(tmp_path):
    assert get_video_frame_rate(tmp_path / 'missing.mp4') == 0.0


# --- get_output_dir ----------------------------------------------------------

@pytest.mark.parametrize(
    'cfg, source, expected_suffix',
    [
        (None, Path('/data/video.mp4'), 'results'),           # default folder
        ({'folder': 'out'}, Path('/data/video.mp4'), 'out'),  # custom relative folder
    ],
)
def test_get_output_dir_relative(cfg, source, expected_suffix):
    result = get_output_dir(source, cfg)
    assert result == source.parent / expected_suffix


def test_get_output_dir_absolute_folder():
    source = Path('/data/video.mp4')
    cfg = {'folder': '/shared/output'}
    result = get_output_dir(source, cfg)
    assert result == Path('/shared/output')


# --- build_result_path -------------------------------------------------------

@pytest.mark.parametrize(
    'result_type, extra_kwargs, expected_name',
    [
        ('processed', {}, 'video.txt'),
        ('video_transformations', {}, 'video_vid_transf.txt'),
        ('geo_transformations', {}, 'video_geo_transf.txt'),
        ('georeferenced', {}, 'video.csv'),
        ('visualized', {'viz_mode': 1, 'ext': 'mp4'}, 'video_mode_1.mp4'),
    ],
)
def test_build_result_path_default_cfg(result_type, extra_kwargs, expected_name):
    source = Path('/data/video.mp4')
    result = build_result_path(source, result_type, **extra_kwargs)
    assert result == source.parent / 'results' / expected_name


def test_build_result_path_video_returns_source():
    source = Path('/data/video.mp4')
    assert build_result_path(source, 'video') == source


def test_build_result_path_unknown_type_returns_none():
    assert build_result_path(Path('/data/video.mp4'), 'unknown') is None


def test_build_result_path_metadata_lands_in_the_output_folder():
    source = Path('/data/PROCESSED/A1.mp4')
    path = build_result_path(source, 'metadata', {'folder': 'results'})
    assert path == Path('/data/PROCESSED/results/A1.yaml')


def test_build_result_path_metadata_honours_the_postfix():
    source = Path('/data/PROCESSED/A1.mp4')
    path = build_result_path(source, 'metadata', {'folder': 'out', 'metadata_postfix': '_run'})
    assert path == Path('/data/PROCESSED/out/A1_run.yaml')


def test_build_result_path_metadata_falls_back_when_the_postfix_key_is_absent():
    """A custom config predating 'metadata_postfix' must still resolve, via DEFAULT_OUTPUT."""
    path = build_result_path(Path('/data/A1.mp4'), 'metadata', {'folder': 'results'})
    assert path.name == 'A1.yaml'


def test_atomic_output_keeps_the_original_when_the_write_fails(tmp_path):
    from geotrax.utils.file_utils import atomic_output
    target = tmp_path / 'result.txt'
    target.write_text('complete')
    with pytest.raises(RuntimeError):
        with atomic_output(target) as tmp:
            tmp.write_text('part')
            raise RuntimeError('interrupted')
    assert target.read_text() == 'complete'
    assert list(tmp_path.iterdir()) == [target]
    with atomic_output(target) as tmp:
        tmp.write_text('new')
    assert target.read_text() == 'new'


def test_atomic_output_keep_suffix_puts_the_real_extension_last(tmp_path):
    from geotrax.utils.file_utils import atomic_output
    target = tmp_path / 'layer.gpkg'
    with atomic_output(target, keep_suffix=True) as tmp:
        assert tmp.name == '.layer.tmp.gpkg'
        tmp.write_text('data')
    assert target.read_text() == 'data'
    assert list(tmp_path.iterdir()) == [target]
    with atomic_output(target) as tmp:
        assert tmp.name == '.layer.gpkg.tmp'
        tmp.write_text('default')


# --- output_folder_exclusion -------------------------------------------------

def test_output_folder_exclusion_relative_folder_is_skipped_by_name():
    assert output_folder_exclusion({'folder': 'out'}) == ('out', None)


def test_output_folder_exclusion_absolute_folder_is_skipped_by_path_only(tmp_path):
    """Its name must not be excluded, or every input folder called 'D1' would be dropped."""
    assert output_folder_exclusion({'folder': str(tmp_path / 'D1')}) == (None, (tmp_path / 'D1').resolve())


def test_output_folder_exclusion_defaults_to_results():
    assert output_folder_exclusion(None) == ('results', None)


# --- run metadata readers ----------------------------------------------------

def _write_run(tmp_path, metadata=None, tracks=False):
    """An input video with the given run-metadata YAML and, optionally, a tracks file."""
    video = tmp_path / 'A1.mp4'
    video.touch()
    (tmp_path / 'results').mkdir()
    if metadata is not None:
        (tmp_path / 'results' / 'A1.yaml').write_text(metadata)
    if tracks:
        (tmp_path / 'results' / 'A1.txt').write_text('0,1,2\n')
    return video


def test_read_recorded_stab_anchor_reads_cut_frame_left(tmp_path):
    video = _write_run(tmp_path, 'processing:\n  cut_frame_left: 12\n')
    assert read_recorded_stab_anchor(video) == 12


@pytest.mark.parametrize('metadata', [None, 'processing: [1, 2]\n', 'processing:\n  cut_frame_left: true\n', ': bad: yaml: ['])
def test_read_recorded_stab_anchor_returns_none_without_a_usable_record(tmp_path, metadata):
    assert read_recorded_stab_anchor(_write_run(tmp_path, metadata)) is None


def test_no_vehicles_detected_when_the_run_recorded_none(tmp_path):
    video = _write_run(tmp_path, 'results:\n  vehicles: 0\n  rows: 0\n')
    assert no_vehicles_detected(video) is True


@pytest.mark.parametrize('metadata, tracks', [
    ('results:\n  vehicles: 0\n', True),         # a tracks file wins over the record
    ('results:\n  vehicles: 3\n', False),        # the tracks file is missing, not empty
    ('run:\n  source: A1.mp4\n', False),         # metadata from before the record existed
    ('results:\n  vehicles: false\n', False),
    (None, False),                                # never extracted
])
def test_no_vehicles_detected_needs_a_zero_record_and_no_tracks(tmp_path, metadata, tracks):
    assert no_vehicles_detected(_write_run(tmp_path, metadata, tracks)) is False


# --- get_ortho_folder ----------------------------------------------------------

@pytest.mark.parametrize(
    'cwd, source',
    [
        ('.', 'PROCESSED/2022/D1/AM1/A1.mp4'),
        ('.', 'PROCESSED'),
        ('PROCESSED', '.'),
        ('PROCESSED', '2022/D1/AM1/A1.mp4'),
        ('PROCESSED/2022/D1/AM1', 'A1.mp4'),
        ('PROCESSED/2022/D1/AM1', '../AM1/A1.mp4'),
    ],
)
def test_the_orthophotos_are_found_from_anywhere_in_the_project(tmp_path, monkeypatch, cwd, source):
    (tmp_path / 'ORTHOPHOTOS').mkdir()
    video = tmp_path / 'PROCESSED' / '2022' / 'D1' / 'AM1' / 'A1.mp4'
    video.parent.mkdir(parents=True)
    video.touch()
    monkeypatch.chdir(tmp_path / cwd)
    found = get_ortho_folder(Path(source), None, logging.getLogger(__name__))
    assert found.resolve() == (tmp_path / 'ORTHOPHOTOS').resolve()


def test_no_project_layout_gives_no_ortho_folder(tmp_path):
    logger = logging.getLogger(__name__)
    assert get_ortho_folder(tmp_path / 'A1.mp4', None, logger, critical=False) is None
    with pytest.raises(SystemExit):
        get_ortho_folder(tmp_path / 'A1.mp4', None, logger)


# --- the flight log and the georeferenced result share a name ------------------

LOG = 'frame,timestamp\n0,2022-10-07 08:00:00.000\n'
RESULT = 'Vehicle_ID,Timestamp,Vehicle_Class\n1,2022-10-07 08:00:00.000,0\n'


@pytest.mark.parametrize('suffix', ['.csv', '.CSV'])
def test_the_flight_log_is_found_in_either_case(tmp_path, suffix):
    (tmp_path / f'A1{suffix}').write_text(LOG)
    assert find_flight_log(tmp_path / 'A1.mp4').read_text() == LOG


def test_a_result_written_next_to_the_video_is_not_a_flight_log(tmp_path):
    (tmp_path / 'A1.csv').write_text(RESULT)
    assert find_flight_log(tmp_path / 'A1.mp4') is None


@pytest.mark.parametrize('content, is_log, is_result', [(LOG, True, False), (RESULT, False, True)])
def test_a_flight_log_never_counts_as_the_georeferenced_result(tmp_path, content, is_log, is_result):
    """With the video's own folder as output folder, both are <video>.csv."""
    video = tmp_path / 'A1.mp4'
    (tmp_path / 'A1.csv').write_text(content)
    for folder in ('.', str(tmp_path)):
        assert result_is_flight_log(video, {'folder': folder}) is is_log
        assert check_if_results_exist(video, 'georeferenced', output_cfg={'folder': folder})[0] is is_result
    assert not result_is_flight_log(video, {'folder': '.', 'georeferenced_postfix': '_geo'})
    assert not result_is_flight_log(video)


@pytest.mark.parametrize('content, is_tracks', [
    ('0,1,' + ','.join(['2.5'] * 12) + '\n', True),   # with stabilization
    (' '.join(['1'] * 10) + '\n', True),              # without
    ('0,1,' + ','.join(['nan'] * 12) + '\n', True),
    ('7000.0 6500.0\n', False),                       # an orthophoto parameter file
    ('flown on Monday, by two pilots\n', False),
    ('', False),
])
def test_is_tracks_file(tmp_path, content, is_tracks):
    path = tmp_path / 'A1.txt'
    path.write_text(content)
    assert is_tracks_file(path) is is_tracks
    assert not is_tracks_file(tmp_path / 'missing.txt')


# --- shared files and sidecar files --------------------------------------------

@pytest.mark.parametrize('keep_suffix', [False, True])
def test_two_processes_writing_a_shared_file_do_not_mix(tmp_path, keep_suffix):
    from geotrax.utils.file_utils import atomic_output
    target = tmp_path / 'A_registration.json'
    with atomic_output(target, keep_suffix, shared=True) as slow:
        slow.write_text('AAAA')
        with atomic_output(target, keep_suffix, shared=True) as fast:
            assert fast != slow
            fast.write_text('B')
        assert target.read_text() == 'B'
    assert target.read_text() == 'AAAA'
    assert list(tmp_path.iterdir()) == [target]
    assert slow.name.startswith('.A_registration.')
    assert slow.name.endswith('.tmp.json' if keep_suffix else '.tmp')


@pytest.mark.parametrize('name, expected', [('._A1.mp4', True), ('A1.mp4', False), ('.A1.mp4', False), ('_A1.mp4', False)])
def test_is_sidecar_file(name, expected):
    from geotrax.utils.file_utils import is_sidecar_file
    assert is_sidecar_file(Path('/data') / name) is expected


def test_the_hint_to_skip_georeferencing_names_its_command(tmp_path, caplog):
    with pytest.raises(SystemExit):
        get_ortho_folder(tmp_path / 'A1.mp4', None, logging.getLogger(__name__))
    assert "--no-geo argument of 'geotrax batch'" in caplog.text
