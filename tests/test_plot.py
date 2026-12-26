# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the pure label and filtering helpers in plot.py."""

import argparse
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from geotrax.plot import (
    AGG_STEM_MAX_LEN,
    GEO_COLUMNS,
    aggregated_stem,
    default_plot_args,
    determine_files_to_process,
    filter_classes,
    generate_plots,
    get_filepaths,
    get_xlabel,
    get_ylabel,
    handle_aggregation,
    label_classes,
    merge_coordinates,
    plot_kinematics_for_vehicle_id,
    process_file,
)

logger = logging.getLogger(__name__)


@pytest.mark.parametrize(
    'key, expected',
    [
        ('X_stabilized', 'X stabilized [px]'),
        ('Ortho_X', 'Ortho X [px]'),
        ('Longitude', 'Longitude [deg]'),
        ('Local_X', 'Local X [m]'),
    ],
)
def test_get_xlabel(key, expected):
    assert get_xlabel(key) == expected


@pytest.mark.parametrize(
    'key, expected',
    [
        ('Y_unstabilized', 'Y unstabilized [px]'),
        ('Ortho_Y', 'Ortho Y [px]'),
        ('Latitude', 'Latitude [deg]'),
        ('Local_Y', 'Local Y [m]'),
    ],
)
def test_get_ylabel(key, expected):
    assert get_ylabel(key) == expected


def test_filter_classes_excludes_listed():
    df = pd.DataFrame({'Vehicle_Class': [0, 1, 2, 3], 'v': [10, 20, 30, 40]})
    result = filter_classes(df, [1, 2])
    assert sorted(result['Vehicle_Class']) == [0, 3]


def test_filter_classes_accepts_string_ids():
    df = pd.DataFrame({'Vehicle_Class': [0, 1, 2], 'v': [1, 2, 3]})
    result = filter_classes(df, ['1'])
    assert sorted(result['Vehicle_Class']) == [0, 2]


def test_filter_classes_empty_filter_is_noop():
    df = pd.DataFrame({'Vehicle_Class': [0, 1, 2]})
    result = filter_classes(df, [])
    assert len(result) == 3


# --- aggregation helpers -----------------------------------------------------

def test_aggregated_stem_joins_stems():
    assert aggregated_stem('A', ['2022-10-07_A_AM1', '2022-10-07_A_PM1']) == 'agg_2022-10-07_A_AM1_2022-10-07_A_PM1'


def test_aggregated_stem_falls_back_when_too_long():
    stems = [f'2022-10-04_A_AM{i}_D3' for i in range(20)]
    stem = aggregated_stem('A', stems)
    assert stem == 'agg_A_20_files'
    assert len(stem) <= AGG_STEM_MAX_LEN


def test_merge_coordinates_first_file_without_results():
    img = {'Unstabilized image coordinates': ['X_unstabilized', 'Y_unstabilized']}
    assert merge_coordinates(None, img) == img
    assert merge_coordinates(img, None) == img


def test_merge_coordinates_keeps_only_shared_systems():
    unstab = {'Unstabilized image coordinates': ['X_unstabilized', 'Y_unstabilized']}
    both = {**unstab, 'Stabilized image coordinates': ['X_stabilized', 'Y_stabilized']}
    assert merge_coordinates(both, unstab) == unstab


# --- choosing the files --------------------------------------------------------

def _folder(tmp_path):
    """A project folder as documented: a video, its flight log beside it, and one result file."""
    (tmp_path / 'A1.mp4').touch()
    (tmp_path / 'A1.csv').write_text('frame,timestamp\n0,2022-10-07 08:00:00.000\n')
    (tmp_path / 'B1.csv').write_text(','.join(GEO_COLUMNS) + '\n')
    (tmp_path / 'B1_vid_transf.txt').touch()
    return tmp_path


def test_a_folder_scan_leaves_out_flight_logs(tmp_path):
    files = determine_files_to_process(_folder(tmp_path), ['transf'], logger)
    assert [f.name for f in files] == ['A1.mp4', 'B1.csv']


def test_the_videos_of_a_batch_run_replace_those_in_the_folder(tmp_path):
    """Videos in nested folders are plotted, and one that batch excluded is not."""
    nested = tmp_path / 'D1' / 'AM1' / 'C1.mp4'
    files = determine_files_to_process(_folder(tmp_path), ['transf'], logger, videos=[nested])
    assert files == [tmp_path / 'B1.csv', nested]


def test_the_videos_of_a_batch_run_are_skipped_by_name_too(tmp_path):
    videos = [tmp_path / 'D1' / 'A1.mp4', tmp_path / 'D1' / 'A1_test.mp4']
    assert determine_files_to_process(tmp_path, ['test'], logger, videos=videos) == videos[:1]


def test_a_folder_scan_leaves_out_text_files_without_tracks(tmp_path):
    (tmp_path / 'notes.txt').write_text('flown on Monday\n')
    (tmp_path / 'empty.txt').touch()
    (tmp_path / 'C1.txt').write_text(' '.join(['1'] * 10) + '\n')
    assert determine_files_to_process(tmp_path, [], logger) == [tmp_path / 'C1.txt']


@pytest.mark.parametrize('folder, listed', [('.', ['A1.mp4', 'B1.csv']), ('results', ['A1.csv', 'A1.mp4', 'A1.txt', 'B1.csv'])])
def test_results_lying_next_to_their_video_are_listed_once(tmp_path, folder, listed):
    """With '-of .' a video and its results share a folder; plotting both counts every trajectory twice."""
    (tmp_path / 'A1.mp4').touch()
    (tmp_path / 'A1.txt').write_text(','.join(['1'] * 14) + '\n')
    for name in ('A1.csv', 'B1.csv'):
        (tmp_path / name).write_text(','.join(GEO_COLUMNS) + '\n')
    files = determine_files_to_process(tmp_path, [], logger, output_cfg={'folder': folder})
    assert [f.name for f in files] == listed


def test_a_location_that_cannot_be_plotted_does_not_stop_the_others():
    data = {'df_img_list': [pd.DataFrame({'a': [1]})], 'df_geo_list': [None], 'filepath_img_base': Path('.'), 'filepath_geo_base': None,
            'img_stems': ['x'], 'geo_stems': [], 'coordinates': (None, None), 'filepath_ortho': None, 'filepath_seg': None}
    with patch('geotrax.plot.plot_data', side_effect=[TypeError('bad'), None]) as plot_data:
        failed = handle_aggregation({'A': data, 'B': data}, {'args': argparse.Namespace(id=0)}, MagicMock())
    assert failed == ['A']
    assert plot_data.call_count == 2


def test_clips_of_the_same_name_in_nested_folders_keep_their_vehicles_apart(tmp_path):
    data = {}
    config = _config(aggregate=True, input=tmp_path)
    for clip in ('A2.mp4', 'D1/AM1/A1.mp4', 'D2/AM1/A1.mp4'):
        df = pd.DataFrame({'Vehicle_ID': [1]})
        with patch('geotrax.plot.get_filepaths', return_value=(None, tmp_path / 'A1.csv', None, None, 'A')), \
                patch('geotrax.plot.read_trajectory_data', return_value=(None, df, (None, None))):
            process_file(tmp_path / clip, None, data, config, logger)
    assert pd.concat(data['A']['df_geo_list'])['Vehicle_ID'].tolist() == ['A2_1', 'D1/AM1/A1_1', 'D2/AM1/A1_1']


def test_an_empty_folder_exits(tmp_path):
    with pytest.raises(SystemExit):
        determine_files_to_process(tmp_path, [], logger)


def _config(**args):
    return {'args': argparse.Namespace(**{'aggregate': False, 'segmentations': False, 'class_filter': None, **args})}


def test_a_video_name_without_letters_needs_no_location_id_for_pixel_plots(tmp_path):
    results = tmp_path / 'results'
    results.mkdir()
    (results / '0001.txt').touch()
    img, geo, _, _, location_id = get_filepaths(tmp_path / '0001.mp4', None, _config(), logger)
    assert (img, geo, location_id) == (results / '0001.txt', None, None)
    with pytest.raises(SystemExit):
        get_filepaths(tmp_path / '0001.mp4', None, _config(aggregate=True), logger)


def test_a_csv_that_is_not_a_trajectory_file_is_reported(tmp_path, caplog):
    log = _folder(tmp_path) / 'A1.csv'
    with pytest.raises(SystemExit) as exc:
        process_file(log, None, {}, _config(), logger)
    assert exc.value.code == 1
    assert 'lacks the column(s) Vehicle_ID' in caplog.text


def _generate(input_path, outcomes):
    config = {'main': {'plotting': {'colors': ['#000000'], 'skip_filenames_with': []}}}
    with patch('geotrax.plot.load_config_all', return_value=config), \
            patch('geotrax.plot.process_file', side_effect=outcomes) as process:
        try:
            generate_plots(default_plot_args(input=input_path), logger)
        except SystemExit as e:
            return process, e.code
    return process, 0


@pytest.mark.parametrize('failure', [ValueError('bad'), SystemExit(1)])
def test_one_unplottable_file_does_not_stop_a_folder(tmp_path, failure):
    for name in ('A1.mp4', 'B1.mp4', 'C1.mp4'):
        (tmp_path / name).touch()
    process, code = _generate(tmp_path, [None, failure, None])
    assert (process.call_count, code) == (3, 1)


def test_a_failure_on_a_single_file_is_raised(tmp_path):
    (tmp_path / 'A1.mp4').touch()
    with pytest.raises(ValueError, match='bad'):
        _generate(tmp_path / 'A1.mp4', [ValueError('bad')])


def test_the_flight_log_of_a_video_is_not_plotted_as_its_result(tmp_path):
    video = _folder(tmp_path) / 'A1.mp4'
    config = {**_config(), 'output': {'folder': '.'}}
    assert get_filepaths(video, None, config, logger)[1] is None
    (tmp_path / 'A1.csv').write_text(','.join(GEO_COLUMNS) + '\n')
    assert get_filepaths(video, None, config, logger)[1] == tmp_path / 'A1.csv'


# --- class names ---------------------------------------------------------------

def test_a_class_without_a_name_is_plotted_under_its_id():
    config = {'class_names': {0: 'vehicle', 1: 'bus'}}
    assert label_classes(pd.Series([3, 0, 2, 0]), config).tolist() == ['3', 'vehicle', '2', 'vehicle']
    assert config['class_names'] == {0: 'vehicle', 1: 'bus', 2: '2', 3: '3'}


def test_complete_class_names_are_left_as_they_are():
    names = {1: 'bus', 0: 'car'}
    config = {'class_names': names}
    assert label_classes(pd.Series([0, 1]), config).tolist() == ['car', 'bus']
    assert list(config['class_names'].items()) == list(names.items())


# --- kinematics of one vehicle -------------------------------------------------

UNDEFINED = '0000-00-00 00:00:00.000'


def _plotted_axis(columns, caplog):
    """Return the x values and the x label that plot_kinematics_for_vehicle_id draws for vehicle 1."""
    df = pd.DataFrame({'Vehicle_ID': 1, 'Vehicle_Speed': 30.0, 'Vehicle_Acceleration': 0.0, **columns})
    config = {'args': argparse.Namespace(id=1, save=False, show=False), 'plotting': {'savefig_font_size': 10}}
    with patch('geotrax.plot.plt') as plt:
        plot_kinematics_for_vehicle_id(df, Path('A1.csv'), config, logger)
    if not plt.plot.called:
        return None, None
    return plt.plot.call_args_list[0].args[0].tolist(), plt.xlabel.call_args_list[0].args[0]


@pytest.mark.parametrize('columns, x, label', [
    ({'Timestamp': ['2022-10-07 08:00:00.000', '2022-10-07 08:00:00.500']}, [0, 0.5], 'Elapsed time [s]'),
    ({'Timestamp': ['2022-10-07 08:00:00', '2022-10-07 08:00:00.500']}, [0, 0.5], 'Elapsed time [s]'),
    ({'Timestamp': [UNDEFINED, '2022-10-07 08:00:01.000', '2022-10-07 08:00:02.000', UNDEFINED]}, [0, 1], 'Elapsed time [s]'),
    ({'Timestamp': [UNDEFINED] * 2, 'Frame_Number': [4, 5]}, [4, 5], 'Frame #'),
    ({'Local_Time': ['08:00:00.000', '08:00:00.250']}, [0, 0.25], 'Elapsed time [s]'),
    ({'Local_Time': ['23:59:59.500', '00:00:00.000', '00:00:00.500']}, [0, 0.5, 1], 'Elapsed time [s]'),
    ({'Local_Time': ['00:00:00.000', '00:00:00.500', '23:59:59.500']}, [0, 0.5, 1], 'Elapsed time [s]'),
    ({'Local_Time': ['00:00:00.000', '00:00:00.500']}, [0, 0.5], 'Elapsed time [s]'),
    ({'Frame_Number': [4, 5]}, [4, 5], 'Frame #'),
    ({'Timestamp': [UNDEFINED] * 2}, None, None),
])
def test_undefined_timestamps_do_not_stop_the_plot_of_a_vehicle(columns, x, label, caplog):
    assert _plotted_axis(columns, caplog) == (x, label)
    partly = x is not None and 'Timestamp' in columns and len(columns['Timestamp']) > len(x)
    assert ('undefined timestamp' in caplog.text) is partly


def test_macos_sidecar_files_are_not_plotted(tmp_path):
    for name in ('A1.mp4', '._A1.mp4'):
        (tmp_path / name).touch()
    assert determine_files_to_process(tmp_path, [], logger) == [tmp_path / 'A1.mp4']
