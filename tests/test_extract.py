# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the pure track post-processing helpers in extract.py."""

import argparse
import inspect
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
import yaml
from ultralytics.data.loaders import LoadPilAndNumpy
from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.trackers.track import TRACKER_MAP, _frame_dt

from geotrax.extract import (
    ClassConf,
    ExtractionError,
    add_processing_args,
    detect_track_stabilize,
    aggregate_results,
    calculate_unique_classes,
    class_conf_mask,
    estimate_vehicle_dimensions,
    interpolate_tracks,
    make_class_conf_callback,
    make_frame_rate_callback,
    postprocess_tracks,
    remove_short_tracks,
    resolve_class_conf,
    resolve_detection_device,
    resolve_max_gap,
    track_with_model,
    update_progress_bar,
)
from geotrax.utils.config_utils import load_config
from geotrax.utils.constants import DEFAULT_FRAME_RATE, DEFAULT_TRACK_BUFFER

logger = logging.getLogger(__name__)


def _parse_processing(argv):
    parser = argparse.ArgumentParser()
    add_processing_args(parser)
    return parser.parse_args(argv)


def test_stab_gpu_flags_default_to_none():
    args = _parse_processing([])
    assert args.stab_gpu is None
    assert args.stab_gpu_device_id is None


def test_stab_gpu_flags_parse():
    args = _parse_processing(['--stab-gpu', '--stab-gpu-device-id', '2'])
    assert args.stab_gpu is True
    assert args.stab_gpu_device_id == 2
    assert _parse_processing(['--no-stab-gpu']).stab_gpu is False


def test_stab_detector_and_device_default_to_none():
    args = _parse_processing([])
    assert args.stab_detector is None
    assert args.stab_device is None


def test_stab_detector_and_device_parse():
    args = _parse_processing(['--stab-detector', 'xfeat', '--stab-device', 'cpu'])
    assert args.stab_detector == 'xfeat'
    assert args.stab_device == 'cpu'
    assert _parse_processing(['-sdet', 'orb', '-sdev', 'auto']).stab_detector == 'orb'


def test_stab_detector_rejects_unknown_value():
    with pytest.raises(SystemExit):
        _parse_processing(['--stab-detector', 'not-a-detector'])
    with pytest.raises(SystemExit):
        _parse_processing(['--stab-device', 'tpu'])


def test_tile_flag_defaults_to_none():
    assert _parse_processing([]).tile is None


@pytest.mark.parametrize(('argv', 'expected'), [
    (['--tile'], True),
    (['--tile', '1280'], 1280),
    (['--tile', '1080', '1920'], [1080, 1920]),
    (['--no-tile'], False),
])
def test_tile_flag_maps_onto_the_ultralytics_tile_forms(argv, expected):
    assert _parse_processing(argv).tile == expected


@pytest.mark.parametrize('argv', [['--tile', '1', '2', '3'], ['--tile', '0'], ['--tile', '-640']])
def test_tile_flag_rejects_invalid_sizes(argv):
    with pytest.raises(SystemExit):
        _parse_processing(argv)


def test_tile_flag_names_an_input_path_it_swallowed(capsys):
    """--tile takes every value after it, so a bare --tile before the video receives the path."""
    with pytest.raises(SystemExit):
        _parse_processing(['--tile', 'video.mp4'])
    err = capsys.readouterr().err
    assert "'video.mp4' is not a window size" in err and 'put the input path before it' in err


def test_deprecated_sahi_flag_still_parses():
    assert _parse_processing(['--sahi']).sahi is True
    assert _parse_processing(['--no-sahi']).sahi is False
    assert _parse_processing([]).sahi is None


def test_deprecated_sahi_flag_is_hidden_from_help():
    parser = argparse.ArgumentParser()
    add_processing_args(parser)
    assert '--sahi' not in parser.format_help()


def test_remove_short_tracks_drops_below_min_length():
    # columns: [frame_id, vehicle_id]; id 1 appears 3x (kept), id 2 appears 2x (dropped)
    tracks = np.array(
        [[0, 1], [1, 1], [2, 1], [0, 2], [1, 2]], dtype=np.float32
    )
    result = remove_short_tracks(tracks, logger, min_length=3)
    assert result.shape == (3, 2)
    assert set(np.unique(result[:, 1])) == {1}


def test_remove_short_tracks_empty():
    empty = np.empty((0, 2), dtype=np.float32)
    assert remove_short_tracks(empty, logger).size == 0


def test_calculate_unique_classes_uses_confidence_weighted_vote():
    # columns: [frame_id, vehicle_id, class_id, conf]
    # id 1: class 0 (conf 0.9) vs class 1 (conf 0.95) -> class 1 wins for all its rows
    tracks = np.array(
        [[0, 1, 0, 0.90], [1, 1, 1, 0.95], [0, 2, 2, 0.80]], dtype=np.float32
    )
    result = calculate_unique_classes(tracks)
    id1_classes = result[result[:, 1] == 1][:, -2]
    np.testing.assert_array_equal(id1_classes, [1, 1])
    # single-detection track keeps its only class
    assert result[result[:, 1] == 2][0, -2] == 2


def test_calculate_unique_classes_handles_arbitrary_class_ids():
    # A high class id (e.g. from a many-class model) must not raise; the vote is dict-based,
    # not sized off a configured class list.
    tracks = np.array([[0, 1, 7, 0.9], [1, 1, 7, 0.8]], dtype=np.float32)
    result = calculate_unique_classes(tracks)
    np.testing.assert_array_equal(result[:, -2], [7, 7])


def test_aggregate_results_concatenates_and_drops_unmatched():
    frame_arr = [np.array([[0], [0]])]
    track_id = [np.array([[1], [-1]])]  # -1 == unmatched detection, must be dropped
    bbox = [np.array([[10, 10, 4, 2], [20, 20, 4, 2]])]
    bbox_stab = [np.array([[11, 11, 4, 2], [21, 21, 4, 2]])]
    class_id = [np.array([[0], [0]])]
    conf = [np.array([[0.9], [0.8]])]
    transforms = [np.zeros((1, 10))]

    tracks, transf = aggregate_results(
        frame_arr, track_id, bbox, bbox_stab, class_id, conf, transforms, logger
    )
    # 12 columns: frame + id + 4 bbox + 4 bbox_stab + class + conf
    assert tracks.shape == (1, 12)
    assert tracks[0, 1] == 1
    assert transf.shape == (1, 10)


# --- estimate_vehicle_dimensions -------------------------------------------

def _make_dim_config():
    return {
        'args': argparse.Namespace(source=Path('dummy.mp4')),
        'extraction': {
            'dimension_estimation': {
                'eps': 5,
                'r0': 6.0,
                'gsd': 0.0545,
                'theta_bar': 15,
                'tau_c': {-1: 1.0},  # l/w >= 1.0 → all bboxes pass ratio check
            }
        },
    }


def test_estimate_vehicle_dimensions_empty_input():
    empty = np.empty((0, 12), dtype=np.float32)
    with patch('geotrax.extract.get_video_dimensions', return_value=(1920, 1080)):
        result = estimate_vehicle_dimensions(empty, _make_dim_config())
    assert result.shape == (0, 14)


def test_estimate_vehicle_dimensions_well_inside_frame():
    # 3 detections for vehicle 1: stationary at frame centre (azimuth=None → ratio fallback)
    # w=100 > h=30 → length=100, width=30; 100/30 > tau_c[-1]=1.0 → kept
    tracks = np.array(
        [[0, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [1, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [2, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9]],
        dtype=np.float32,
    )
    with patch('geotrax.extract.get_video_dimensions', return_value=(1920, 1080)):
        result = estimate_vehicle_dimensions(tracks, _make_dim_config())
    assert result.shape == (3, 14)
    np.testing.assert_allclose(result[:, -2], 100.0)  # length_px
    np.testing.assert_allclose(result[:, -1], 30.0)   # width_px


def test_estimate_vehicle_dimensions_boundary_vehicle_gets_nan():
    # Vehicle right at frame edge: x=5, w=20 → x-w/2=-5, which fails the eps=5 check
    tracks = np.array(
        [[0, 1, 5, 540, 20, 10, 5, 540, 20, 10, 0, 0.9]],
        dtype=np.float32,
    )
    with patch('geotrax.extract.get_video_dimensions', return_value=(1920, 1080)):
        result = estimate_vehicle_dimensions(tracks, _make_dim_config())
    assert result.shape == (1, 14)
    assert np.isnan(result[0, -2])
    assert np.isnan(result[0, -1])


# --- interpolate_tracks -------------------------------------------------------

def test_interpolate_tracks_empty_input():
    empty = np.empty((0, 14), dtype=np.float32)
    result = interpolate_tracks(empty, logger, max_gap=30)
    assert result.size == 0


def test_interpolate_tracks_no_gaps_adds_flag_column():
    # Consecutive frames (0, 1, 2) — no gaps, only is_interpolated column added.
    tracks = np.zeros((3, 14), dtype=np.float32)
    tracks[:, 0] = [0, 1, 2]   # frame_id
    tracks[:, 1] = [1, 1, 1]   # vehicle_id
    result = interpolate_tracks(tracks, logger, max_gap=30)
    assert result.shape == (3, 15)
    np.testing.assert_array_equal(result[:, 14], [0, 0, 0])   # all detected


def test_interpolate_tracks_fills_gap_with_linear_interpolation():
    # Vehicle 1: frames 0 and 3 — gap of 2 frames (1 and 2 must be inserted).
    tracks = np.zeros((2, 14), dtype=np.float32)
    tracks[0, 0] = 0;  tracks[0, 1] = 1;  tracks[0, 6] = 0.0   # x_stab at frame 0
    tracks[1, 0] = 3;  tracks[1, 1] = 1;  tracks[1, 6] = 3.0   # x_stab at frame 3
    result = interpolate_tracks(tracks, logger, max_gap=30)
    assert result.shape == (4, 15)
    # Check frame ids are complete
    frames = result[result[:, 1] == 1, 0].astype(int)
    np.testing.assert_array_equal(sorted(frames), [0, 1, 2, 3])
    # Check x_stab (col 6) is linearly interpolated
    sorted_idx = np.argsort(result[:, 0])
    x_vals = result[sorted_idx, 6]
    np.testing.assert_allclose(x_vals, [0.0, 1.0, 2.0, 3.0], atol=1e-5)
    # Detected rows have flag 0, interpolated have flag 1
    flags = result[sorted_idx, 14]
    np.testing.assert_array_equal(flags, [0, 1, 1, 0])


def test_interpolate_tracks_dimensions_unchanged_by_interpolation():
    # Dimension columns (12, 13) are per-track constants; after interpolation they must
    # be identical in the interpolated rows (linear interpolation of equal values).
    tracks = np.zeros((2, 14), dtype=np.float32)
    tracks[0, 0] = 0;  tracks[0, 1] = 1;  tracks[0, 12] = 5.0;  tracks[0, 13] = 2.0
    tracks[1, 0] = 2;  tracks[1, 1] = 1;  tracks[1, 12] = 5.0;  tracks[1, 13] = 2.0
    result = interpolate_tracks(tracks, logger, max_gap=30)
    assert result.shape == (3, 15)
    np.testing.assert_allclose(result[:, 12], 5.0)
    np.testing.assert_allclose(result[:, 13], 2.0)


def test_interpolate_tracks_multiple_tracks_independent():
    # Two tracks with independent gaps — no cross-contamination.
    tracks = np.zeros((4, 14), dtype=np.float32)
    tracks[0, 0] = 0;  tracks[0, 1] = 1   # track 1, frame 0
    tracks[1, 0] = 2;  tracks[1, 1] = 1   # track 1, frame 2  (gap at frame 1)
    tracks[2, 0] = 0;  tracks[2, 1] = 2   # track 2, frame 0
    tracks[3, 0] = 1;  tracks[3, 1] = 2   # track 2, frame 1  (no gap)
    result = interpolate_tracks(tracks, logger, max_gap=30)
    # track 1 gets 1 synthetic row; track 2 gets none → 5 rows total, 15 columns
    assert result.shape == (5, 15)
    t1_rows = result[result[:, 1] == 1]
    t2_rows = result[result[:, 1] == 2]
    assert len(t1_rows) == 3
    assert len(t2_rows) == 2
    assert int(t1_rows[t1_rows[:, 14] == 1, 0][0]) == 1   # synthetic row is frame 1


def test_interpolate_tracks_skips_gap_exceeding_max_gap():
    # Vehicle 1: frames 0 and 5 — gap of 4 frames, exceeds max_gap=2, so left unfilled.
    tracks = np.zeros((2, 14), dtype=np.float32)
    tracks[0, 0] = 0;  tracks[0, 1] = 1
    tracks[1, 0] = 5;  tracks[1, 1] = 1
    result = interpolate_tracks(tracks, logger, max_gap=2)
    assert result.shape == (2, 15)   # no synthetic rows added
    np.testing.assert_array_equal(result[:, 14], [0, 0])


# --- postprocess_tracks (smoke test) ----------------------------------------

def _make_postprocess_config(interpolate=False, tracker_params=None):
    # Mirrors the real shape returned by load_config_all() (config_utils.py): 'tracker' is
    # never a key of 'main' — it's exposed as 'tracker_active' + 'tracker_params' instead.
    if tracker_params is None:
        tracker_params = {'track_buffer': 30}
    return {
        'main': {
            'extraction': {
                'min_track_length': 3,
                'interpolate': interpolate,
                'dimension_estimation': {
                    'eps': 5, 'r0': 6.0, 'gsd': 0.0545, 'theta_bar': 15, 'tau_c': {-1: 1.0},
                },
            },
            'tracker_active': 'botsort',
            'tracker_params': tracker_params,
            'args': argparse.Namespace(source=Path('dummy.mp4'), interpolate=interpolate),
        }
    }


def test_postprocess_tracks_removes_short_and_adds_dimension_columns():
    # vehicle 1: 3 consecutive rows (kept), vehicle 2: 2 rows (removed)
    tracks = np.array(
        [[0, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [1, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [2, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [0, 2, 480, 270, 100, 30, 480, 270, 100, 30, 0, 0.9],
         [1, 2, 480, 270, 100, 30, 480, 270, 100, 30, 0, 0.9]],
        dtype=np.float32,
    )
    with patch('geotrax.extract.get_video_dimensions', return_value=(1920, 1080)):
        result = postprocess_tracks(tracks, _make_postprocess_config(interpolate=False), logger)
    assert result.shape == (3, 14)   # 14 columns — no is_interpolated when disabled
    assert set(result[:, 1].astype(int)) == {1}


def test_postprocess_tracks_with_interpolation_adds_15th_column():
    # vehicle 1: frames 0 and 2 (gap at frame 1); interpolation inserts the missing row.
    tracks = np.array(
        [[0, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [1, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [2, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9]],
        dtype=np.float32,
    )
    with patch('geotrax.extract.get_video_dimensions', return_value=(1920, 1080)):
        result = postprocess_tracks(tracks, _make_postprocess_config(interpolate=True), logger)
    assert result.shape[1] == 15   # is_interpolated column present
    np.testing.assert_array_equal(result[:, 14], [0, 0, 0])   # no gaps → all detected


def test_postprocess_tracks_falls_back_to_default_track_buffer_when_missing(caplog):
    # tracker_params empty (neither 'track_buffer' nor 'max_age') -> DEFAULT_TRACK_BUFFER
    # is used instead of raising, and a warning is logged.
    tracks = np.array(
        [[0, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [1, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9],
         [2, 1, 960, 540, 100, 30, 960, 540, 100, 30, 0, 0.9]],
        dtype=np.float32,
    )
    config = _make_postprocess_config(interpolate=True, tracker_params={})
    with patch('geotrax.extract.get_video_dimensions', return_value=(1920, 1080)), \
         patch('geotrax.extract.interpolate_tracks', wraps=interpolate_tracks) as mock_interp, \
         caplog.at_level(logging.WARNING):
        result = postprocess_tracks(tracks, config, logger)
    assert mock_interp.call_args.args[2] == DEFAULT_TRACK_BUFFER
    assert any("no 'track_buffer' or 'max_age' parameter" in r.message for r in caplog.records)
    assert result.shape[1] == 15


@pytest.mark.parametrize(('params', 'frame_rate', 'expected'), [
    ({'track_buffer': 45}, 30.0, 45),
    ({'max_age': 10.0}, 30.0, 300),
    ({'max_age': 10.0}, 29.97, 300),
    ({'max_age': 2.0}, 5.0, 10),
    ({'max_age': 0.01}, 30.0, 1),
    ({'max_age': 1.0}, 0.0, DEFAULT_FRAME_RATE),
])
def test_max_gap_is_how_long_the_tracker_keeps_a_lost_track(params, frame_rate, expected):
    """In frames as given, or in seconds times the video's frame rate for a tracker with max_age."""
    cfg = {'tracker_active': 'any', 'tracker_params': params, 'args': argparse.Namespace(source=Path('dummy.mp4'))}
    with patch('geotrax.extract.get_video_frame_rate', return_value=frame_rate):
        assert resolve_max_gap(cfg, logger) == expected


@pytest.mark.parametrize(('frame_rate', 'expected'), [(59.94, 59.94), (5.0, 5.0), (0.0, DEFAULT_FRAME_RATE)])
def test_frame_rate_callback_reaches_the_time_step_of_the_tracker(frame_rate, expected):
    """Ultralytics takes single frames to come at 30 fps unless the dataset says otherwise."""
    dataset = LoadPilAndNumpy(np.zeros((8, 8, 3), dtype=np.uint8))
    make_frame_rate_callback(frame_rate)(SimpleNamespace(dataset=dataset))
    assert _frame_dt(dataset, 0) == pytest.approx(1 / expected)


# --- run metadata ------------------------------------------------------------------------------

def _metadata_config(source, output_cfg, **overrides):
    """A minimal load_config_all()-shaped config, enough to drive save_results()."""
    main = {
        'args': SimpleNamespace(source=source, cfg='default'),
        'output': output_cfg,
        'processing': {'cut_frame_left': 0, 'cut_frame_right': None},
        'extraction': {'save_stab': False, 'interpolate': False},
        'class_names': {0: 'Car'},
        'class_names_source': 'model',
        'model_configured': 'hf://rfonod/geo-trax/model.pt',
        'tracker_active': 'botsort',
        'tracker_params': {'track_buffer': 30},
        'visualization': {'show_lanes': False},
        'plotting': {}, 'batch': {}, 'input': {},
    }
    main.update(overrides)
    return {'main': main, 'ultralytics': {'model': '/tmp/model.pt', 'conf': 0.25},
            'stabilo': {'gpu': False}, 'georef': {}}


def _run_save_results(tmp_path, output_cfg, **overrides):
    from geotrax.extract import save_results
    source = tmp_path / 'A1.mp4'
    source.touch()
    config = _metadata_config(source, output_cfg, **overrides)
    save_results(np.zeros((0, 14)), np.zeros((0, 10)), config, logger, output_cfg)
    return source


def test_run_metadata_is_written_inside_the_output_folder(tmp_path):
    source = _run_save_results(tmp_path, {'folder': 'results'})
    assert (tmp_path / 'results' / 'A1.yaml').is_file()
    assert not source.with_suffix('.yaml').exists()  # no longer written next to the video


def test_run_metadata_honours_the_configured_postfix(tmp_path):
    _run_save_results(tmp_path, {'folder': 'out', 'metadata_postfix': '_run'})
    assert (tmp_path / 'out' / 'A1_run.yaml').is_file()


def test_run_metadata_records_the_effective_configuration(tmp_path):
    """
    The point of the file: it must show what the run used, not what the config file said.
    save_results() reads the config dict, which sync_args_with_config has already reconciled
    with the CLI flags, so a --cut-frame-left 10 run records 10.
    """
    _run_save_results(tmp_path, {'folder': 'results'},
                      processing={'cut_frame_left': 10, 'cut_frame_right': 90},
                      extraction={'save_stab': False, 'interpolate': True})
    written = yaml.safe_load((tmp_path / 'results' / 'A1.yaml').read_text())
    assert written['processing'] == {'cut_frame_left': 10, 'cut_frame_right': 90}
    assert written['extraction']['interpolate'] is True
    assert written['output']['folder'] == 'results'


def test_save_results_removes_stale_outputs_of_an_earlier_run(tmp_path):
    """With no new tracks or transforms, older files must not be left for later stages to read."""
    (tmp_path / 'results').mkdir()
    stale_tracks = tmp_path / 'results' / 'A1.txt'
    stale_transforms = tmp_path / 'results' / 'A1_vid_transf.txt'
    stale_tracks.write_text('0,1,2\n')
    stale_transforms.write_text('1,1,0,0,0,1,0,0,0,1\n')
    _run_save_results(tmp_path, {'folder': 'results'})
    assert not stale_tracks.exists()
    assert not stale_transforms.exists()
    assert (tmp_path / 'results' / 'A1.yaml').is_file()


def test_save_results_writes_the_tracks_file_without_leftovers(tmp_path):
    from geotrax.extract import save_results
    source = tmp_path / 'A1.mp4'
    source.touch()
    output_cfg = {'folder': 'results'}
    tracks = np.array([[0, 1, 10, 20, 4, 2, 10, 20, 4, 2, 0, 0.9, 4.5, 1.8]], dtype=np.float32)
    save_results(tracks, np.zeros((0, 10)), _metadata_config(source, output_cfg), logger, output_cfg)
    assert np.loadtxt(tmp_path / 'results' / 'A1.txt', delimiter=',').shape == (14,)
    assert sorted(p.name for p in (tmp_path / 'results').iterdir()) == ['A1.txt', 'A1.yaml']
    assert yaml.safe_load((tmp_path / 'results' / 'A1.yaml').read_text())['results'] == {'vehicles': 1, 'rows': 1}


def test_run_metadata_records_a_video_in_which_nothing_was_detected(tmp_path):
    """No tracks file is written then, so the zero count is what tells later stages the video is done."""
    _run_save_results(tmp_path, {'folder': 'results'})
    written = yaml.safe_load((tmp_path / 'results' / 'A1.yaml').read_text())
    assert written['results'] == {'vehicles': 0, 'rows': 0}
    assert not (tmp_path / 'results' / 'A1.txt').exists()


def test_aggregate_results_raises_instead_of_returning_empty_tracks():
    from geotrax.extract import ExtractionError
    with pytest.raises(ExtractionError):
        aggregate_results([np.zeros((2, 1))], [np.zeros((3, 1))], [np.zeros((2, 4))], [], [np.zeros((2, 1))],
                          [np.zeros((2, 1))], [], logger)


# --- Per-class confidence thresholds ------------------------------------------

def test_resolve_class_conf_null_keeps_global_threshold():
    cc = resolve_class_conf({'conf': 0.25, 'classes': [0, 1, 2, 3]}, {'class_conf': None}, logger)
    assert cc == ClassConf(0.25, 0.25, None)


def test_resolve_class_conf_missing_key_keeps_global_threshold():
    assert resolve_class_conf({'conf': 0.3}, {}, logger).thresholds is None


def test_resolve_class_conf_lowers_predict_conf_to_the_minimum():
    cc = resolve_class_conf({'conf': 0.25, 'classes': None}, {'class_conf': {1: 0.1, 2: 0.6}}, logger)
    assert cc.predict_conf == pytest.approx(0.1)
    assert cc.default == pytest.approx(0.25)
    assert cc.thresholds == {1: 0.1, 2: 0.6}


def test_resolve_class_conf_higher_thresholds_keep_global_predict_conf():
    cc = resolve_class_conf({'conf': 0.25, 'classes': None}, {'class_conf': {2: 0.6}}, logger)
    assert cc.predict_conf == pytest.approx(0.25)


def test_resolve_class_conf_null_global_conf_uses_track_fallback():
    cc = resolve_class_conf({'conf': None, 'classes': None}, {'class_conf': {2: 0.6}}, logger)
    assert cc.default == pytest.approx(0.1)


def test_resolve_class_conf_accepts_string_keys():
    cc = resolve_class_conf({'conf': 0.25, 'classes': None}, {'class_conf': {'2': 0.5}}, logger)
    assert cc.thresholds == {2: 0.5}


@pytest.mark.parametrize('class_conf', [
    0.5,
    [0.5],
    {'car': 0.5},
    {True: 0.5},
    {2: 1.5},
    {2: -0.1},
    {2: 'high'},
    {2: True},
])
def test_resolve_class_conf_rejects_invalid_values(class_conf):
    with pytest.raises(ValueError, match='class_conf'):
        resolve_class_conf({'conf': 0.25, 'classes': None}, {'class_conf': class_conf}, logger)


def test_resolve_class_conf_warns_about_excluded_classes(caplog):
    with caplog.at_level(logging.WARNING):
        resolve_class_conf({'conf': 0.25, 'classes': [0, 1]}, {'class_conf': {3: 0.5}}, logger)
    assert any('[3]' in r.message for r in caplog.records)


def test_class_conf_mask_applies_per_class_and_default_thresholds():
    cc = ClassConf(0.1, 0.25, {1: 0.1, 2: 0.6})
    cls = np.array([0, 0, 1, 2, 2])
    conf = np.array([0.2, 0.3, 0.15, 0.5, 0.7])
    np.testing.assert_array_equal(class_conf_mask(cls, conf, cc), [False, True, True, False, True])


def test_class_conf_mask_is_strict_like_ultralytics_nms():
    cc = ClassConf(0.25, 0.25, {2: 0.6})
    np.testing.assert_array_equal(class_conf_mask(np.array([2, 0]), np.array([0.6, 0.25]), cc), [False, False])


def _fake_predictor(rows, feats=None):
    result = Results(
        orig_img=np.zeros((108, 192, 3), dtype=np.uint8),
        path='frame.jpg',
        names={0: 'car', 1: 'bus', 2: 'truck'},
        boxes=torch.tensor(rows, dtype=torch.float32),
    )
    if feats is not None:
        result.feats = feats
    return SimpleNamespace(results=[result])


def test_class_conf_callback_filters_boxes_before_the_tracker():
    predictor = _fake_predictor([
        [0, 0, 10, 10, 0.20, 0],
        [0, 0, 10, 10, 0.30, 0],
        [0, 0, 10, 10, 0.50, 2],
        [0, 0, 10, 10, 0.70, 2],
    ])
    make_class_conf_callback(ClassConf(0.1, 0.25, {2: 0.6}))(predictor)
    boxes = predictor.results[0].boxes
    np.testing.assert_allclose(boxes.conf.numpy(force=True), [0.3, 0.7])
    np.testing.assert_array_equal(boxes.cls.numpy(force=True), [0, 2])
    assert predictor.results[0].path == 'frame.jpg'


def test_class_conf_callback_slices_reid_features():
    feats = torch.arange(3, dtype=torch.float32).reshape(3, 1)
    predictor = _fake_predictor([
        [0, 0, 10, 10, 0.9, 0],
        [0, 0, 10, 10, 0.5, 2],
        [0, 0, 10, 10, 0.8, 2],
    ], feats=feats)
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    np.testing.assert_array_equal(predictor.results[0].feats.numpy(), [[0.0], [2.0]])


def test_class_conf_callback_leaves_unaffected_results_untouched():
    predictor = _fake_predictor([[0, 0, 10, 10, 0.9, 0]])
    original = predictor.results[0]
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    assert predictor.results[0] is original


def test_class_conf_callback_can_drop_every_box():
    predictor = _fake_predictor([[0, 0, 10, 10, 0.5, 2]])
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    assert len(predictor.results[0].boxes) == 0


def test_class_conf_callback_filters_the_tracktrack_loose_detections():
    predictor = _fake_predictor([[0, 0, 10, 10, 0.9, 0]])
    loose = _fake_predictor([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.5, 2]]).results[0]
    predictor.results[0]._loose = (loose, 0.95)
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    kept, iou = predictor.results[0]._loose
    np.testing.assert_array_equal(kept.boxes.cls.numpy(force=True), [0])
    assert iou == 0.95


def test_class_conf_callback_keeps_the_loose_detections_on_a_filtered_result():
    """Results indexing drops `_loose`; without it tracktrack silently skips its recovery step."""
    predictor = _fake_predictor([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.5, 2]])
    loose = _fake_predictor([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.3, 0]]).results[0]
    predictor.results[0]._loose = (loose, 0.95)
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    result = predictor.results[0]
    np.testing.assert_array_equal(result.boxes.cls.numpy(force=True), [0])
    np.testing.assert_allclose(result._loose[0].boxes.conf.numpy(force=True), [0.9, 0.3])


def _candidates(rows):
    return torch.tensor(rows, dtype=torch.float32), (1088, 1920)


def test_class_conf_callback_filters_the_candidates_of_the_ultralytics_tracker():
    predictor = _fake_predictor([[0, 0, 10, 10, 0.9, 0]])
    predictor.results[0]._candidates = _candidates([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.5, 2]])
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    rows, shape = predictor.results[0]._candidates
    np.testing.assert_array_equal(rows[:, 5], [0])
    assert shape == (1088, 1920)


def test_class_conf_callback_keeps_the_candidates_on_a_filtered_result():
    """Results indexing drops `_candidates`; without them the tracker silently skips its recovery step."""
    predictor = _fake_predictor([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.5, 2]])
    predictor.results[0]._candidates = _candidates([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.3, 0]])
    make_class_conf_callback(ClassConf(0.25, 0.25, {2: 0.6}))(predictor)
    result = predictor.results[0]
    np.testing.assert_array_equal(result.boxes.cls.numpy(force=True), [0])
    np.testing.assert_allclose(result._candidates[0][:, 4], [0.9, 0.3])


def test_ultralytics_still_names_the_candidates_as_the_filter_expects():
    """The attribute is private to Ultralytics; renamed, the filter would silently stop carrying it over."""
    assert '._candidates = ' in inspect.getsource(DetectionPredictor)


@pytest.mark.parametrize('preset', ['default', 'confident', 'lenient', 'stable'])
def test_every_shipped_tracker_block_names_an_ultralytics_tracker(preset):
    blocks = {k: v for k, v in load_config(preset, logger)['tracker'].items() if k != 'active'}
    assert {block['tracker_type'] for block in blocks.values()} == set(blocks) <= set(TRACKER_MAP)


@pytest.mark.parametrize('preset', ['default', 'confident', 'lenient', 'stable'])
def test_presets_ship_class_conf_disabled(preset):
    assert load_config(preset, logger)['extraction']['class_conf'] is None


# --- detection device ----------------------------------------------------------------------------

@pytest.mark.parametrize(('device', 'cuda', 'mps', 'expected'), [
    (None, False, True, 'mps'),
    ('', False, True, 'mps'),
    (None, True, True, None),
    (None, False, False, None),
    ('cpu', False, True, 'cpu'),
    (0, False, True, 0),
    ([0, 1], True, False, [0, 1]),
])
def test_an_empty_detection_device_falls_back_to_apple_gpu_only_without_cuda(device, cuda, mps, expected):
    """Ultralytics never picks 'mps' by itself; an explicit device, 'cpu' included, is kept."""
    cfg = {'device': device}
    with patch('torch.cuda.is_available', return_value=cuda), \
            patch('torch.backends.mps.is_available', return_value=mps):
        resolve_detection_device(cfg, logging.getLogger(__name__))
    assert cfg['device'] == (device if expected is None else expected)


# --- reading the video -------------------------------------------------------

def _track(tmp_path, frames=10, cut_frame_left=0, stated_frames=None):
    """Run the extraction loop on a small synthetic video with a detector that finds nothing."""
    video = tmp_path / 'A1.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    empty = SimpleNamespace(boxes=Results(np.zeros((48, 64, 3)), path='', names={}, boxes=torch.zeros((0, 7))).boxes, speed={'inference': 1.0})
    model = SimpleNamespace(add_callback=lambda *_: None, track=lambda *_, **__: [empty])
    config = load_config('default', logger)
    config['extraction']['stabilize'] = False
    config['args'] = argparse.Namespace(source=video, cut_frame_left=cut_frame_left, cut_frame_right=None, verbose=False)
    capture = cv2.VideoCapture(str(video))
    stated = {cv2.CAP_PROP_FRAME_COUNT: stated_frames} if stated_frames else {}
    reader = SimpleNamespace(
        isOpened=capture.isOpened, read=capture.read, release=capture.release,
        get=lambda prop: stated.get(prop, capture.get(prop)),
    )

    with patch('geotrax.extract.cv2.VideoCapture', return_value=reader):
        return track_with_model(model, {'main': config, 'ultralytics': config['ultralytics'], 'stabilo': config['stabilo']}, logger)


def test_a_video_without_vehicles_gives_no_tracks(tmp_path, caplog):
    tracks, _ = _track(tmp_path)
    assert tracks.size == 0
    assert 'could be read' not in caplog.text


def test_a_start_past_the_end_of_the_video_is_an_error(tmp_path):
    """Zero processed frames would otherwise be recorded as a video without vehicles."""
    with pytest.raises(ExtractionError, match='10 frame.s. could be read, starting from cut_frame_left=50'):
        _track(tmp_path, cut_frame_left=50)


def test_a_frame_range_that_ends_before_it_starts_is_an_error():
    """It would otherwise process one frame and be recorded as a video without vehicles."""
    args = argparse.Namespace(source=Path('A1.mp4'), cut_frame_left=20, cut_frame_right=10)
    with patch('geotrax.extract.load_config_all', return_value={}), \
            pytest.raises(ExtractionError, match='cut_frame_right=10 lies before cut_frame_left=20'):
        detect_track_stabilize(args, logger)


@pytest.mark.parametrize('stated, warned', [(15, False), (16, True)])
def test_a_video_that_ends_over_a_second_early_is_reported(tmp_path, caplog, stated, warned):
    _track(tmp_path, stated_frames=stated)
    assert ('Only 10 of the' in caplog.text) is warned


def _stabilized_tracks(tmp_path, mask_use):
    """Track two still vehicles over a textured, slowly moving clip with the real Stabilizer."""
    texture = cv2.resize(np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8), (640, 480),
                         interpolation=cv2.INTER_NEAREST)
    video = tmp_path / 'A1.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5, (640, 480))
    for shift in range(4):
        writer.write(np.roll(texture, 3 * shift, axis=1))
    writer.release()
    boxes = torch.tensor([[100., 100, 140, 120, 1, 0.9, 0], [300, 200, 340, 220, 2, 0.9, 1]])
    result = SimpleNamespace(boxes=Results(texture, path='', names={}, boxes=boxes).boxes, speed={'inference': 1.0})
    model = SimpleNamespace(add_callback=lambda *_: None, track=lambda *_, **__: [result])
    config = load_config('default', logger)
    config['stabilo']['mask_use'] = mask_use
    config['args'] = argparse.Namespace(source=video, cut_frame_left=0, cut_frame_right=None, verbose=False)
    return track_with_model(model, {'main': config, 'ultralytics': config['ultralytics'], 'stabilo': config['stabilo']}, logger)


@pytest.mark.parametrize('mask_use', [True, False])
def test_boxes_are_stabilized_with_and_without_the_vehicle_mask(tmp_path, mask_use):
    tracks, transforms = _stabilized_tracks(tmp_path, mask_use)
    assert tracks.shape == (8, 12)
    assert transforms.shape == (3, 10)
    expected = tracks[:, 2] - 3 * tracks[:, 0]
    assert np.allclose(tracks[:, 6], expected, atol=1.0)


def test_the_verbose_progress_bar_shows_a_class_without_a_name_by_its_id():
    shown = {}
    config = {'args': argparse.Namespace(verbose=True), 'class_names': {0: 'vehicle'}}
    speed = {'preprocess': 1.0, 'inference': 1.0, 'postprocess': 1.0}
    update_progress_bar(SimpleNamespace(set_postfix=shown.update), {0: 4, 2: 1}, speed, [], config)
    assert (shown['vehic'], shown['2']) == (4, 1)


def test_outdated_georeferenced_results_go_with_the_tracks(tmp_path, caplog):
    """Plots and aggregation would otherwise still use the vehicles of the earlier extraction."""
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'A1.csv').write_text('Vehicle_ID,Vehicle_Class\n1,0\n')
    (results / 'A1_geo_transf.txt').write_text('1,0,0,0,1,0,0,0,1\n')
    (results / 'A2.csv').write_text('Vehicle_ID,Vehicle_Class\n1,0\n')
    _run_save_results(tmp_path, {'folder': 'results'})
    assert sorted(p.name for p in results.iterdir()) == ['A1.yaml', 'A2.csv']
    assert 'A1.csv' in caplog.text


def test_a_flight_log_at_the_result_path_is_never_removed(tmp_path):
    (tmp_path / 'A1.csv').write_text('frame,timestamp\n0,a\n')
    _run_save_results(tmp_path, {'folder': '.'})
    assert (tmp_path / 'A1.csv').read_text() == 'frame,timestamp\n0,a\n'


@pytest.mark.parametrize('extraction, refused', [
    ({'stabilize': True, 'save_stab': True}, True),
    ({'stabilize': True, 'save_stab': False}, False),
    ({'stabilize': False, 'save_stab': True}, False),
])
def test_tracks_and_transforms_must_not_share_a_file(tmp_path, extraction, refused):
    config = _metadata_config(tmp_path / 'A1.mp4', {'folder': 'results', 'tracks_postfix': '', 'stab_transform_postfix': ''},
                              extraction=extraction)
    args = SimpleNamespace(source=tmp_path / 'A1.mp4', cut_frame_left=0, cut_frame_right=None)
    with patch('geotrax.extract.load_config_all', return_value=config), \
            patch('geotrax.extract.resolve_class_conf', side_effect=LookupError('went on')), \
            pytest.raises(ExtractionError if refused else LookupError) as error:
        detect_track_stabilize(args, logger)
    assert ('stab_transform_postfix' in str(error.value)) is refused
