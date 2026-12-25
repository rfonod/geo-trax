# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the aggregation helpers shared with tools/find_source_id.py and tools/check_dataset.py."""

import argparse
import importlib.util
import logging
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from geotrax.aggregate import aggregate_results, group_result_files, load_source_rows, trace_dataset_vehicle
from geotrax.utils.logging_utils import setup_logger

logger = logging.getLogger(__name__)


def _tool(name):
    """Import a script of tools/, which is not a package."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result_rows(vehicle_ids, timestamp='2022-10-07 08:00:00.000', with_timestamp=True):
    """Build a minimal georeferenced CSV frame with one row per vehicle ID."""
    n = len(vehicle_ids)
    df = pd.DataFrame({
        'Vehicle_ID': vehicle_ids,
        'Ortho_X': range(n), 'Ortho_Y': range(n), 'Local_X': [float(v) for v in vehicle_ids], 'Local_Y': 0.0,
        'Latitude': 37.0, 'Longitude': 126.0, 'Vehicle_Length': 4.5, 'Vehicle_Width': 1.8,
        'Vehicle_Class': 0, 'Vehicle_Speed': 30.0, 'Vehicle_Acceleration': 0.0,
        'Road_Section': 1, 'Lane_Number': 2, 'Visibility': 1,
    })
    if with_timestamp:
        df.insert(1, 'Timestamp', timestamp)
    return df


def _write(tmp_path, drone, name, df, date='2022-10-07', session='AM1'):
    path = tmp_path / date / drone / session / 'results' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def test_load_source_rows_skips_header_only_and_timestampless(tmp_path):
    empty = _write(tmp_path, 'D1', 'A1.csv', _result_rows([]))
    no_ts = _write(tmp_path, 'D2', 'A1.csv', _result_rows([1, 2], with_timestamp=False))
    assert load_source_rows(empty, 'D1', logger) is None
    assert load_source_rows(no_ts, 'D2', logger) is None


def test_load_source_rows_drops_only_undefined_timestamps(tmp_path):
    df = _result_rows([1, 2, 3])
    df.loc[1, 'Timestamp'] = '0000-00-00 00:00:00.000'
    rows = load_source_rows(_write(tmp_path, 'D1', 'A1.csv', df), 'D1', logger)
    assert rows['Vehicle_ID'].tolist() == [1, 3]
    assert (rows['Drone_ID'] == 1).all()
    assert rows['Local_Time'].tolist() == ['08:00:00.000'] * 2


def test_group_result_files_orders_by_drone_number_and_skips_bad_drone_folders(tmp_path):
    files = [
        _write(tmp_path, 'D10', 'A1.csv', _result_rows([1])),
        _write(tmp_path, 'D2', 'A1.csv', _result_rows([1])),
        _write(tmp_path, 'drone3', 'A1.csv', _result_rows([1])),
    ]
    groups = group_result_files(files, 'results', logger)
    assert list(groups) == [('2022-10-07', 'A', 'AM1')]
    assert [drone for _, drone in groups[('2022-10-07', 'A', 'AM1')]] == ['D2', 'D10']


def test_trace_dataset_vehicle_replays_skipped_files(tmp_path):
    """A header-only and a timestamp-less file before the source must not shift the offsets."""
    _write(tmp_path, 'D1', 'A0.csv', _result_rows([]))
    _write(tmp_path, 'D1', 'A1.csv', _result_rows([1, 2, 5]))
    _write(tmp_path, 'D2', 'A0.csv', _result_rows([1, 2, 3, 4, 5, 6, 7], with_timestamp=False))
    source = _write(tmp_path, 'D2', 'A1.csv', _result_rows([1, 3]))

    assert trace_dataset_vehicle(tmp_path, '2022-10-07_A_AM1', 8, 'results', logger) == (source, 3)
    assert trace_dataset_vehicle(tmp_path, '2022-10-07_A_AM1', 5, 'results', logger)[1] == 5
    assert trace_dataset_vehicle(tmp_path, '2022-10-07_A_AM1', 7, 'results', logger) == (None, None)


def test_trace_dataset_vehicle_handles_underscores_in_the_folder_names(tmp_path):
    _write(tmp_path, 'D1', 'A1.csv', _result_rows([1, 2, 3, 4, 5]))
    in_session = _write(tmp_path, 'D1', 'A1.csv', _result_rows([1, 2]), session='AM1_2')
    in_date = _write(tmp_path, 'D1', 'A1.csv', _result_rows([1, 2]), date='2022_10_08')
    assert trace_dataset_vehicle(tmp_path, '2022-10-07_A_AM1_2', 2, 'results', logger) == (in_session, 2)
    assert trace_dataset_vehicle(tmp_path, '2022-10-07_A_AM1_2', 5, 'results', logger) == (None, None)
    assert trace_dataset_vehicle(tmp_path, '2022_10_08_A_AM1', 1, 'results', logger) == (in_date, 1)
    assert trace_dataset_vehicle(tmp_path, 'dataset', 1, 'results', logger) == (None, None)


# --- the command and the dataset tools -----------------------------------------

def _aggregate(tmp_path, source=None, overrides=None):
    """Aggregate tmp_path/PROCESSED (or `source`) into the default DATASET folder and return the exit code."""
    args = argparse.Namespace(input=source or tmp_path / 'PROCESSED', output_folder=None, cfg='default', set=overrides)
    try:
        aggregate_results(args, setup_logger('test_aggregate_cli', False, tmp_path / 'logs'))
    except SystemExit as e:
        return e.code
    return 0


def _dataset(tmp_path, *parts):
    return pd.read_csv(tmp_path.joinpath('DATASET', *parts), dtype={'Road_Section': str})


def test_a_complete_aggregation_succeeds_and_keeps_section_labels(tmp_path):
    rows = _result_rows([1, 2, 3])
    rows['Road_Section'] = ['11', '01', None]
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', rows)
    _write(tmp_path / 'PROCESSED', 'D2', 'A1.csv', _result_rows([]))
    assert _aggregate(tmp_path) == 0
    dataset = _dataset(tmp_path, '2022-10-07_A', '2022-10-07_A_AM1.csv')
    assert dataset['Road_Section'].fillna('').tolist() == ['11', '01', '']


def test_a_file_that_fails_makes_the_aggregation_exit_1(tmp_path):
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2]))
    _write(tmp_path / 'PROCESSED', 'D2', 'A1.csv', _result_rows([1]).drop(columns='Visibility'))
    assert _aggregate(tmp_path) == 1
    assert len(_dataset(tmp_path, '2022-10-07_A', '2022-10-07_A_AM1.csv')) == 2


def test_a_group_that_cannot_be_written_makes_the_aggregation_exit_1(tmp_path):
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2]))
    _write(tmp_path / 'PROCESSED', 'D1', 'B1.csv', _result_rows([1, 2]))
    (tmp_path / 'DATASET').mkdir()
    (tmp_path / 'DATASET' / '2022-10-07_A').touch()
    assert _aggregate(tmp_path) == 1
    assert len(_dataset(tmp_path, '2022-10-07_B', '2022-10-07_B_AM1.csv')) == 2


@pytest.mark.parametrize('drone, with_timestamp', [('drone1', True), ('D1', False)])
def test_an_aggregation_without_any_usable_result_exits_1(tmp_path, drone, with_timestamp):
    _write(tmp_path / 'PROCESSED', drone, 'A1.csv', _result_rows([1], with_timestamp=with_timestamp))
    assert _aggregate(tmp_path) == 1


def test_find_source_id_accepts_a_path_relative_to_the_dataset_folder(tmp_path, monkeypatch):
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2]))
    source = _write(tmp_path / 'PROCESSED', 'D2', 'A1.csv', _result_rows([1, 2]))
    _aggregate(tmp_path)
    monkeypatch.chdir(tmp_path / 'DATASET')
    source_id, video = _tool('find_source_id').find_source_id(Path('2022-10-07_A/2022-10-07_A_AM1.csv'), 3, logger)
    assert (source_id, video) == (1, source.parents[1] / 'A1.MP4')


def test_find_source_id_refuses_a_file_name_without_its_group(tmp_path, caplog):
    path = tmp_path / 'dataset.csv'
    _result_rows([1]).to_csv(path, index=False)
    with pytest.raises(SystemExit) as exc:
        _tool('find_source_id').find_source_id(path, 1, logger, processed_folder=tmp_path)
    assert exc.value.code == 1
    assert '<date>_<location>_<session>.csv' in caplog.text


@pytest.mark.parametrize('in_dataset', [True, False])
def test_check_dataset_lists_every_violation_with_or_without_its_source(tmp_path, in_dataset):
    rows = _result_rows(list(range(1, 81)))
    rows['Vehicle_Speed'] = 200.0
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', rows)
    _aggregate(tmp_path)
    path = tmp_path / 'DATASET' / '2022-10-07_A' / '2022-10-07_A_AM1.csv'
    if not in_dataset:
        path = Path(shutil.copy(path, tmp_path / 'copy.csv'))
    log_path = tmp_path / 'check.log'
    args = argparse.Namespace(input=path, cfg='default', speed_threshold=130, acceleration_threshold=12)
    _tool('check_dataset').validate_speed_acceleration(args, setup_logger('test_check_dataset', False, log_path))
    log = log_path.read_text(encoding='utf-8')
    assert sum(line.split()[1:2] == [path.name] for line in log.splitlines()) == 80
    assert log.count('A1.MP4') == (80 if in_dataset else 0)
    assert ('No DATASET folder above' in log) is not in_dataset


@pytest.mark.parametrize('cwd, source, dataset', [
    ('PROCESSED', '.', 'DATASET'),
    ('PROCESSED/2022-10-07', '..', 'DATASET'),
    ('PROCESSED/2022-10-07', '.', 'PROCESSED/DATASET'),
])
def test_a_dot_as_input_stands_for_the_folder_it_names(tmp_path, monkeypatch, cwd, source, dataset):
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1]))
    monkeypatch.chdir(tmp_path / cwd)
    assert _aggregate(tmp_path, Path(source)) == 0
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*_AM1.csv')] == [
        f'{dataset}/2022-10-07_A/2022-10-07_A_AM1.csv']


def test_a_csv_without_a_location_in_its_name_is_skipped(tmp_path, caplog):
    _write(tmp_path / 'PROCESSED', 'D1', '0001.csv', _result_rows([1]))
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2]))
    assert _aggregate(tmp_path) == 0
    assert 'no location ID' in caplog.text
    assert len(_dataset(tmp_path, '2022-10-07_A', '2022-10-07_A_AM1.csv')) == 2


def test_an_interrupted_aggregation_keeps_the_earlier_dataset(tmp_path, monkeypatch):
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2]))
    assert _aggregate(tmp_path) == 0
    before = {p: p.read_bytes() for p in (tmp_path / 'DATASET').rglob('*') if p.is_file()}

    def stop_midway(self, path, **kwargs):
        Path(path).write_text('Vehicle_ID\n1\n')
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, 'to_csv', stop_midway)
    with pytest.raises(KeyboardInterrupt):
        _aggregate(tmp_path)
    assert {p: p.read_bytes() for p in (tmp_path / 'DATASET').rglob('*') if p.is_file()} == before


def test_two_spellings_of_a_location_do_not_overwrite_each_other(tmp_path, caplog):
    """On a case-insensitive file system (macOS, Windows), both groups have the same output file."""
    (tmp_path / 'case').touch()
    if not (tmp_path / 'CASE').exists():
        pytest.skip('the file system tells upper from lower case')
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2, 3]))
    _write(tmp_path / 'PROCESSED', 'D2', 'a1.csv', _result_rows([1, 2]))
    assert _aggregate(tmp_path) == 1
    assert 'one spelling' in caplog.text
    datasets = list((tmp_path / 'DATASET').rglob('*.csv'))
    assert len(datasets) == 1
    assert pd.read_csv(datasets[0])['Drone_ID'].nunique() == 1


@pytest.mark.parametrize('with_frame_number', [True, False])
def test_a_track_across_midnight_keeps_its_order(tmp_path, with_frame_number):
    rows = _result_rows([1, 1, 1, 2])
    rows['Timestamp'] = ['2022-10-07 23:59:59.900', '2022-10-08 00:00:00.000', '2022-10-08 00:00:00.100',
                         '2022-10-07 23:59:59.900']
    rows['Local_X'] = [0.0, 1.0, 2.0, 9.0]
    if with_frame_number:
        rows['Frame_Number'] = [0, 1, 2, 0]
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', rows)
    assert _aggregate(tmp_path) == 0
    assert _dataset(tmp_path, '2022-10-07_A', '2022-10-07_A_AM1.csv')['Local_X'].tolist() == [0.0, 1.0, 2.0, 9.0]


def test_a_backward_clock_step_does_not_reorder_the_frames(tmp_path):
    rows = _result_rows([1, 1, 1, 1])
    rows['Timestamp'] = [f'2022-10-07 08:00:00.{ms:03d}' for ms in (0, 33, 23, 56)]
    rows['Local_X'] = [0.0, 1.0, 2.0, 3.0]
    rows['Frame_Number'] = [0, 1, 2, 3]
    _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', rows)
    assert _aggregate(tmp_path) == 0
    assert _dataset(tmp_path, '2022-10-07_A', '2022-10-07_A_AM1.csv')['Local_X'].tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize('timestamp', [1665129133.5, 1665129133500, 20221007080000])
def test_numeric_timestamps_are_not_read_as_dates(tmp_path, caplog, timestamp):
    path = _write(tmp_path, 'D1', 'A1.csv', _result_rows([1, 2], timestamp=timestamp))
    assert load_source_rows(path, 'D1', logger) is None
    assert 'are numbers' in caplog.text


def test_a_nested_output_folder_is_grouped_and_traced(tmp_path):
    for drone, ids in (('D1', [1, 2, 3]), ('D2', [1, 2])):
        path = tmp_path / 'PROCESSED' / '2022-10-07' / drone / 'AM1' / 'out' / 'results' / 'A1.csv'
        path.parent.mkdir(parents=True)
        _result_rows(ids).to_csv(path, index=False)
    assert _aggregate(tmp_path, overrides=['output.folder=out/results']) == 0
    assert _dataset(tmp_path, '2022-10-07_A', '2022-10-07_A_AM1.csv')['Drone_ID'].tolist() == [1, 1, 1, 2, 2]
    assert trace_dataset_vehicle(tmp_path / 'PROCESSED', '2022-10-07_A_AM1', 5, 'out/results', logger) == (path, 2)
    for tool in ('find_source_id', 'check_dataset'):
        source_id, video = _tool(tool).find_source_id(
            tmp_path / 'DATASET' / '2022-10-07_A' / '2022-10-07_A_AM1.csv', 5, logger, output_cfg={'folder': 'out/results'})
        assert (source_id, video) == (2, tmp_path / 'PROCESSED' / '2022-10-07' / 'D2' / 'AM1' / 'A1.MP4')


@pytest.mark.parametrize('tool', ['find_source_id', 'check_dataset'])
@pytest.mark.parametrize('video, expected', [('A1.mov', 'A1.mov'), ('A1.mp4', 'A1.mp4'), (None, 'A1.MP4')])
def test_the_source_video_is_found_whatever_its_suffix_and_the_postfix(tmp_path, tool, video, expected):
    results = _write(tmp_path / 'PROCESSED', 'D1', 'A1_geo.csv', _result_rows([1, 2]))
    clip_folder = results.parents[1]
    (clip_folder / 'A1.csv').write_text('frame,timestamp\n')
    if video:
        (clip_folder / video).touch()
    assert _aggregate(tmp_path) == 0
    dataset = tmp_path / 'DATASET' / '2022-10-07_A' / '2022-10-07_A_AM1.csv'
    output_cfg = {'folder': 'results', 'georeferenced_postfix': '_geo'}
    _, found = _tool(tool).find_source_id(dataset, 2, logger, output_cfg=output_cfg)
    assert (found.parent, found.name) == (clip_folder, expected)


def test_the_archive_lists_its_files_in_order(tmp_path, monkeypatch):
    for session in ('PM1', 'AM1', 'AM2'):
        _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1]), session=session)
    unsorted_glob = Path.glob
    monkeypatch.setattr(Path, 'glob', lambda self, *a, **k: iter(sorted(unsorted_glob(self, *a, **k), reverse=True)))
    assert _aggregate(tmp_path) == 0
    with zipfile.ZipFile(tmp_path / 'DATASET' / '2022-10-07_A.zip') as archive:
        assert archive.namelist() == [f'2022-10-07_A_{session}.csv' for session in ('AM1', 'AM2', 'PM1')]


@pytest.mark.parametrize('folder', ['results', '/shared/results'])
def test_a_rejected_run_leaves_no_dataset_folder(tmp_path, folder):
    (tmp_path / 'PROCESSED').mkdir()
    assert _aggregate(tmp_path, overrides=[f'output.folder={folder}']) == 1
    assert [p.name for p in tmp_path.iterdir() if p.name != 'logs'] == ['PROCESSED']


def test_macos_sidecar_files_are_no_results(tmp_path):
    results = _write(tmp_path / 'PROCESSED', 'D1', 'A1.csv', _result_rows([1, 2]))
    results.with_name('._A1.csv').write_bytes(b'\x00\x05\x16\x07\xff\n\xff')
    assert _aggregate(tmp_path) == 0
    assert trace_dataset_vehicle(tmp_path / 'PROCESSED', '2022-10-07_A_AM1', 2, 'results', logger) == (results, 2)
