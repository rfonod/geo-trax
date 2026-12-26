# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the pure filtering and decision helpers in batch_process.py."""

import argparse
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from geotrax.batch_process import (
    ACTION_EXTRACT,
    ACTION_GEOREF,
    MissingInputError,
    filter_files_to_process,
    handle_existing_results,
    parse_cli_args,
    process_file,
    process_input,
    should_process_file,
)
from geotrax.utils.file_utils import determine_suffix_and_fourcc

logger = logging.getLogger(__name__)


def _args(overwrite=False, yes=False, folders_exclude=None, exclude_patterns=None, dry_run=False):
    return argparse.Namespace(
        overwrite=overwrite,
        yes=yes,
        folders_exclude=folders_exclude or [],
        exclude_patterns=exclude_patterns,
        dry_run=dry_run,
    )


# --- filter_files_to_process -------------------------------------------------

def test_filter_files_excludes_by_folder_name():
    files = [Path('PROCESSED/v.mp4'), Path('VIDEOS/v.mp4')]
    result = filter_files_to_process(files, _args(folders_exclude=['PROCESSED']), logger)
    assert result == [Path('VIDEOS/v.mp4')]


def test_filter_files_excludes_by_pattern():
    files = [Path('VIDEOS/drone_test.mp4'), Path('VIDEOS/v.mp4')]
    result = filter_files_to_process(files, _args(exclude_patterns=['drone']), logger)
    assert result == [Path('VIDEOS/v.mp4')]


def test_filter_files_passes_all_when_no_exclusions():
    files = [Path('VIDEOS/v1.mp4'), Path('VIDEOS/v2.mp4')]
    result = filter_files_to_process(files, _args(), logger)
    assert result == files


def test_filter_files_both_criteria_applied():
    files = [
        Path('PROCESSED/v1.mp4'),   # excluded folder
        Path('VIDEOS/drone.mp4'),   # excluded pattern
        Path('VIDEOS/v2.mp4'),      # passes both
    ]
    result = filter_files_to_process(
        files, _args(folders_exclude=['PROCESSED'], exclude_patterns=['drone']), logger
    )
    assert result == [Path('VIDEOS/v2.mp4')]


# --- handle_existing_results -------------------------------------------------

def test_handle_existing_results_not_exists_returns_true():
    assert handle_existing_results(Path('v.mp4'), _args(), logger, exists=False, action='extract') is True


def test_handle_existing_results_exists_no_overwrite_returns_false():
    assert handle_existing_results(Path('v.mp4'), _args(overwrite=False), logger, exists=True, action='extract') is False


def test_handle_existing_results_exists_overwrite_yes_returns_true():
    assert handle_existing_results(Path('v.mp4'), _args(overwrite=True, yes=True), logger, exists=True, action='extract') is True


@pytest.mark.parametrize('user_input, expected', [('y', True), ('n', False)])
def test_handle_existing_results_exists_overwrite_prompts(user_input, expected):
    with patch('builtins.input', return_value=user_input):
        result = handle_existing_results(
            Path('v.mp4'), _args(overwrite=True, yes=False), logger, exists=True, action='extract'
        )
    assert result is expected


def test_a_dry_run_never_asks_to_overwrite():
    with patch('builtins.input', side_effect=AssertionError('prompted')):
        args = _args(overwrite=True, dry_run=True)
        assert handle_existing_results(Path('v.mp4'), args, logger, exists=True, action='extract') is True


@pytest.mark.parametrize('flags', [
    ['--viz-only', '--geo-only'], ['--viz-only', '--plot-only'], ['--geo-only', '--plot-only'], ['--geo-only', '--no-geo'],
])
def test_flags_that_leave_no_stage_to_run_are_a_usage_error(flags, capsys):
    with patch('sys.argv', ['geotrax', 'v.mp4', *flags]), pytest.raises(SystemExit) as stop:
        parse_cli_args()
    assert stop.value.code == 2
    assert 'cannot be combined' in capsys.readouterr().err


@pytest.mark.parametrize('flags', [['--viz-only', '--no-geo'], ['--plot-only', '--no-geo'], ['--geo-only']])
def test_flags_that_leave_a_stage_to_run_are_accepted(flags):
    with patch('sys.argv', ['geotrax', 'v.mp4', *flags]):
        parse_cli_args()


def test_the_reference_frame_of_one_video_does_not_reach_the_next():
    """Georeferencing adopts the anchor recorded for a video in the args that all videos share."""
    args = _process_file_args(ref_frame=0)
    with patch('geotrax.batch_process.process_step', side_effect=lambda *_: setattr(args, 'ref_frame', 20)):
        process_file(Path('a.mp4'), args, logger)
    assert args.ref_frame == 0


def test_filter_files_excludes_nested_folders():
    files = [Path('archive/2024/v1.mp4'), Path('archive/v2.mp4'), Path('keep/v3.mp4')]
    result = filter_files_to_process(files, _args(folders_exclude=['archive']), logger)
    assert result == [Path('keep/v3.mp4')]


def test_filter_files_ignores_folder_names_above_the_scan_root():
    files = [Path('/data/P/keep/v.mp4')]
    result = filter_files_to_process(files, _args(folders_exclude=['data']), logger, Path('/data/P'))
    assert result == files


def test_filter_files_tolerates_null_folders_exclude():
    files = [Path('VIDEOS/v.mp4')]
    args = _args()
    args.folders_exclude = None
    assert filter_files_to_process(files, args, logger) == files


# --- process_file isolation --------------------------------------------------

def _process_file_args(**overrides):
    args = argparse.Namespace(
        viz_only=False, geo_only=False, plot_only=False, no_geo=True,
        save=False, show=False, plot_save=False, plot_show=False,
        input=Path('/videos'), dry_run=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_process_file_contains_a_stage_sys_exit():
    """A stage that calls sys.exit must not terminate a directory run (SystemExit is a BaseException)."""
    with patch('geotrax.batch_process.process_step', side_effect=SystemExit(1)):
        assert process_file(Path('bad.mp4'), _process_file_args(), logger) is False


def test_process_file_contains_a_stage_exception():
    with patch('geotrax.batch_process.process_step', side_effect=RuntimeError('boom')):
        assert process_file(Path('bad.mp4'), _process_file_args(), logger) is False


def test_process_file_reports_success():
    with patch('geotrax.batch_process.process_step'):
        assert process_file(Path('good.mp4'), _process_file_args(), logger) is True


def test_geo_only_skips_visualization():
    """--geo-only must not reach the visualization stage, which cfg -> visualization -> save enables."""
    with patch('geotrax.batch_process.process_step') as step:
        process_file(Path('v.mp4'), _process_file_args(geo_only=True, no_geo=False, save=True), logger)
    actions = [call.args[3] for call in step.call_args_list]
    assert 'Visualizing' not in actions and 'Georeferencing' in actions


def test_filter_files_excludes_videos_directly_inside_an_excluded_scan_root():
    """Pointing batch straight at an output folder must not ingest the annotated videos in it."""
    files = [Path('/p/D1/results/v_mode_0.mp4'), Path('/p/D1/results/sub/w.mp4')]
    result = filter_files_to_process(files, _args(folders_exclude=['results']), logger, Path('/p/D1/results'))
    assert result == []


def test_filter_files_resolves_a_dot_scan_root(tmp_path, monkeypatch):
    root = tmp_path / 'results'
    root.mkdir()
    monkeypatch.chdir(root)
    files = [Path('v_mode_0.mp4')]
    assert filter_files_to_process(files, _args(folders_exclude=['results']), logger, Path('.')) == []


# --- process_input interruption ----------------------------------------------

def _run_process_input(tmp_path, process_file_effect, plotting_effect=None):
    (tmp_path / 'a.mp4').touch()
    (tmp_path / 'b.mp4').touch()
    args = argparse.Namespace(
        input=tmp_path, cfg=None, cut_frame_right=None, folders_exclude=[], exclude_patterns=None,
        plot_save=True, plot_show=False, viz_only=False, geo_only=False,
    )
    with patch('geotrax.batch_process.load_config', return_value={}), \
            patch('geotrax.batch_process.sync_args_with_config'), \
            patch('geotrax.batch_process.process_file', side_effect=process_file_effect), \
            patch('geotrax.batch_process.run_plotting', side_effect=plotting_effect) as plotting, \
            patch.object(logger, 'error') as error:
        with pytest.raises(SystemExit) as exc:
            process_input(args, logger)
    return exc.value.code, plotting, error


def test_interrupted_run_reports_failures_and_exits_non_zero(tmp_path):
    code, plotting, error = _run_process_input(tmp_path, [False, KeyboardInterrupt])
    assert code == 130
    plotting.assert_not_called()
    assert any('a.mp4' in call.args[0] for call in error.call_args_list)


def test_interrupted_run_without_failures_still_exits_non_zero(tmp_path):
    code, _, _ = _run_process_input(tmp_path, [True, KeyboardInterrupt])
    assert code == 130


def test_completed_run_with_failures_exits_one(tmp_path):
    code, plotting, _ = _run_process_input(tmp_path, [False, True])
    assert code == 1
    plotting.assert_called_once()


@pytest.mark.parametrize('failure', [ValueError('bad'), SystemExit(1)])
def test_a_plotting_failure_exits_one_and_keeps_the_list_of_failed_videos(tmp_path, failure):
    code, _, error = _run_process_input(tmp_path, [False, True], plotting_effect=failure)
    messages = [call.args[0] for call in error.call_args_list]
    assert code == 1
    assert any('Plotting failed' in message for message in messages)
    assert any('1 video(s) could not be processed' in message and 'a.mp4' in message for message in messages)


def test_an_interrupted_plotting_pass_exits_130(tmp_path):
    code, _, _ = _run_process_input(tmp_path, [True, True], plotting_effect=KeyboardInterrupt)
    assert code == 130


def test_plotting_gets_the_videos_of_the_run_from_nested_folders(tmp_path):
    (tmp_path / 'D1' / 'AM1').mkdir(parents=True)
    (tmp_path / 'D1' / 'AM1' / 'c.mp4').touch()
    _, plotting, _ = _run_process_input(tmp_path, [False, True, True])
    assert sorted(f.name for f in plotting.call_args.args[3]) == ['a.mp4', 'b.mp4', 'c.mp4']


@pytest.mark.parametrize('name', ['missing.mp4', 'tracks.txt'])
def test_an_input_that_is_no_video_or_folder_exits_one(tmp_path, name):
    (tmp_path / 'tracks.txt').touch()
    with pytest.raises(SystemExit) as exc:
        process_input(argparse.Namespace(input=tmp_path / name), logger)
    assert exc.value.code == 1



def test_filter_files_excludes_an_absolute_output_folder_by_path_only(tmp_path):
    """An absolute -of /x/D1 must skip that folder, not every input folder named 'D1'."""
    out = tmp_path / 'out' / 'D1'
    files = [tmp_path / 'data' / 'D1' / 'v.mp4', out / 'v_mode_0.mp4']
    result = filter_files_to_process(files, _args(), logger, tmp_path, out.resolve())
    assert result == [tmp_path / 'data' / 'D1' / 'v.mp4']


def test_absolute_output_folder_name_is_not_added_to_folders_exclude(tmp_path):
    (tmp_path / 'data' / 'D1').mkdir(parents=True)
    (tmp_path / 'data' / 'D1' / 'v.mp4').touch()
    args = argparse.Namespace(
        input=tmp_path / 'data' / 'D1', cfg=None, cut_frame_right=None, folders_exclude=['results'],
        exclude_patterns=None, plot_save=False, plot_show=False, viz_only=False, geo_only=False,
    )
    config = {'output': {'folder': str(tmp_path / 'out' / 'D1')}}
    with patch('geotrax.batch_process.load_config', return_value=config), \
            patch('geotrax.batch_process.sync_args_with_config'), \
            patch('geotrax.batch_process.process_file', return_value=True) as processed:
        process_input(args, logger)
    assert args.folders_exclude == ['results']
    assert [call.args[0].name for call in processed.call_args_list] == ['v.mp4']


# --- videos without tracks ---------------------------------------------------

def _video(tmp_path, vehicles=None):
    """An input video, with run metadata recording `vehicles` when given, and never a tracks file."""
    video = tmp_path / 'A1.mp4'
    video.touch()
    if vehicles is not None:
        (tmp_path / 'results').mkdir()
        (tmp_path / 'results' / 'A1.yaml').write_text(f'results:\n  vehicles: {vehicles}\n  rows: 0\n')
    return video


def _stage_args(**overrides):
    args = argparse.Namespace(overwrite=False, yes=False, dry_run=False, geo_only=False, viz_only=False)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_a_video_with_nothing_detected_counts_as_extracted(tmp_path):
    video = _video(tmp_path, vehicles=0)
    assert should_process_file(video, _stage_args(), logger, ACTION_EXTRACT) is False
    assert should_process_file(video, _stage_args(overwrite=True, yes=True), logger, ACTION_EXTRACT) is True


@pytest.mark.parametrize('overrides', [{}, {'geo_only': True}, {'dry_run': True}])
def test_a_video_with_nothing_detected_skips_georeferencing_without_failing(tmp_path, overrides):
    assert should_process_file(_video(tmp_path, vehicles=0), _stage_args(**overrides), logger, ACTION_GEOREF) is False


@pytest.mark.parametrize('vehicles', [None, 5])
def test_geo_only_on_a_video_that_was_never_extracted_fails(tmp_path, vehicles):
    """No tracks and no zero-vehicle record: the requested stage cannot run, so the video fails."""
    with pytest.raises(MissingInputError, match='extract the video first'):
        should_process_file(_video(tmp_path, vehicles), _stage_args(geo_only=True), logger, ACTION_GEOREF)


def test_a_dry_run_that_extracts_expects_the_tracks_to_be_missing(tmp_path):
    assert should_process_file(_video(tmp_path), _stage_args(dry_run=True), logger, ACTION_GEOREF) is True


def test_a_dry_run_with_geo_only_still_reports_the_missing_tracks(tmp_path):
    with pytest.raises(MissingInputError):
        should_process_file(_video(tmp_path), _stage_args(dry_run=True, geo_only=True), logger, ACTION_GEOREF)


def test_geo_only_on_a_never_extracted_video_marks_it_failed(tmp_path):
    args = _process_file_args(geo_only=True, no_geo=False, overwrite=False, yes=False)
    assert process_file(_video(tmp_path), args, logger) is False


# --- the flight log is no result -----------------------------------------------

def _batch_file_args(tmp_path, **overrides):
    return argparse.Namespace(**{
        'input': tmp_path / 'A1.mp4', 'viz_only': False, 'geo_only': False, 'plot_only': False, 'no_geo': False,
        'overwrite': True, 'yes': True, 'dry_run': False, 'save': False, 'show': False, 'plot_save': False, 'plot_show': False,
        **overrides})


@pytest.mark.parametrize('overrides, runs', [({}, False), ({'geo_only': True}, False), ({'no_geo': True}, True)])
def test_a_flight_log_at_the_result_path_fails_the_video_before_extraction(tmp_path, caplog, overrides, runs):
    (tmp_path / 'A1.mp4').touch()
    (tmp_path / 'A1.csv').write_text('frame,timestamp\n0,a\n')
    with patch('geotrax.batch_process.detect_track_stabilize') as extract, \
            patch('geotrax.batch_process.georeference') as georef:
        done = process_file(tmp_path / 'A1.mp4', _batch_file_args(tmp_path, **overrides), logger, {'folder': '.'})
    assert (done, extract.called, georef.called) == (runs, runs, False)
    assert ('would overwrite its flight log' in caplog.text) is not runs


# --- annotated videos of an earlier run ----------------------------------------

def _visualize_in_batch(tmp_path, existing, **overrides):
    """Run the visualization step of one video in modes 0 and 2 and return the modes that were rendered."""
    (tmp_path / 'A1.mp4').touch()
    (tmp_path / 'results').mkdir()
    (tmp_path / 'results' / 'A1.txt').touch()
    suffix = determine_suffix_and_fourcc()[0]
    for mode in existing:
        (tmp_path / 'results' / f'A1_mode_{mode}.{suffix}').touch()
    args = _batch_file_args(tmp_path, viz_only=True, viz_mode=[0, 2], cfg='default',
                            **{'save': True, 'overwrite': False, **overrides})
    rendered = []
    with patch('geotrax.batch_process.visualize_results', side_effect=lambda args, logger: rendered.extend(args.viz_mode)):
        assert process_file(tmp_path / 'A1.mp4', args, logger, {'folder': 'results'})
    assert args.viz_mode == [0, 2]
    return rendered


@pytest.mark.parametrize('existing, overrides, rendered', [
    ([], {}, [0, 2]),
    ([0], {}, [2]),
    ([0, 2], {}, []),
    ([0], {'overwrite': True}, [0, 2]),
    ([0, 2], {'overwrite': True}, [0, 2]),
    ([0, 2], {'save': False, 'show': True}, [0, 2]),
    ([0], {'save': False, 'show': True}, [0, 2]),
])
def test_only_missing_annotated_videos_are_rendered(tmp_path, existing, overrides, rendered):
    assert _visualize_in_batch(tmp_path, existing, **overrides) == rendered


def test_a_preview_alone_never_asks_to_overwrite(tmp_path):
    with patch('builtins.input', side_effect=AssertionError('asked')):
        assert _visualize_in_batch(tmp_path, [0, 2], save=False, show=True, overwrite=True, yes=False) == [0, 2]


def test_macos_sidecar_files_are_no_videos():
    files = [Path('D1/A1.mp4'), Path('D1/._A1.mp4')]
    assert filter_files_to_process(files, _args(), logger) == files[:1]


@pytest.mark.parametrize('postfixes', [{'geo_transform_postfix': ''}, {'geo_transform_postfix': '_vid_transf'}])
def test_a_homography_that_would_replace_other_results_fails_before_extraction(tmp_path, caplog, postfixes):
    (tmp_path / 'A1.mp4').touch()
    with patch('geotrax.batch_process.detect_track_stabilize') as extract, \
            patch('geotrax.batch_process.georeference'):
        done = process_file(tmp_path / 'A1.mp4', _batch_file_args(tmp_path), logger, {'folder': 'results', **postfixes})
    assert (done, extract.called) == (False, False)
    assert 'geo_transform_postfix' in caplog.text
