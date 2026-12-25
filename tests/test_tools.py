# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the standalone scripts of tools/ (those of the flight logs and the dataset checks have their own files)."""

import argparse
import importlib.util
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
from ultralytics.engine.results import Results

from geotrax.utils.file_utils import companion_video, set_video_rotation
from geotrax.utils.logging_utils import setup_logger

logger = logging.getLogger(__name__)

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
needs_ffmpeg = pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='needs ffmpeg')


def _tool(name):
    """Import a script of tools/, which is not a package."""
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(module, monkeypatch, tmp_path, *argv):
    """Run a tool's main() with the given command line and return its exit status."""
    monkeypatch.setattr(sys, 'argv', [module.__name__, *map(str, argv), '-lp', str(tmp_path / 'logs')])
    try:
        module.main()
    except SystemExit as e:
        return e.code or 0
    return 0


def _flight_log(path, n=60, step=1, jump_at=None, jump_s=3.0, rel_alt=None, iso=None):
    """Write a synthetic flight log of n frames, with an optional clock jump, altitude change or ISO change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    seconds = np.arange(n) * step / 30
    if jump_at is not None:
        seconds[jump_at:] += jump_s
    times = pd.Timestamp('2022-10-04 07:05:00') + pd.to_timedelta(seconds, unit='s')
    pd.DataFrame({
        'frame': range(n), 'timestamp': times.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3], 'iso': iso or [100] * n,
        'shutter': '1/1000.0', 'fnum': 2.8, 'ev': 0.0, 'ct': 5000, 'color_md': 'default', 'focal_len': 24.0,
        'latitude': 37.39611, 'longitude': 126.63283, 'rel_alt': rel_alt or [145.0] * n, 'abs_alt': 150.0,
    }).to_csv(path, index=False)
    return path


# --- the video next to a flight log ---------------------------------------------------------------

def test_companion_video_is_the_existing_file_else_the_dji_name(tmp_path):
    log = tmp_path / 'A1.csv'
    assert companion_video(log) == tmp_path / 'A1.MP4'
    (tmp_path / 'A1.mov').touch()
    assert companion_video(log).samefile(tmp_path / 'A1.mov')


# --- finding and fixing anomalies -----------------------------------------------------------------

@pytest.fixture
def processed(tmp_path):
    """A PROCESSED folder: a clean clip, one that drops by 20 m, one whose clock jumps and one with an ISO change."""
    folder = tmp_path / 'PROCESSED'
    session = folder / '2022-10-04' / 'D1' / 'AM1'
    _flight_log(session / 'A1.CSV')
    _flight_log(session / 'B1.CSV', rel_alt=[145.0] * 30 + [125.0] * 30)
    _flight_log(session / 'C1.CSV', n=1200, jump_at=600)
    _flight_log(session / 'D1.CSV', iso=[100] * 30 + [800] * 30)
    for name in ('A1', 'B1', 'C1', 'D1'):
        (session / f'{name}.MP4').write_text('video')
    return folder


def test_finder_reports_drops_and_gives_the_jump_only_for_clips_that_have_one(processed, tmp_path, monkeypatch):
    assert _run(_tool('find_cut_video_issues'), monkeypatch, tmp_path, processed, '-s', '-f') == 0
    anomalies = pd.read_csv(processed / 'flight_log_anomalies.csv').set_index('location_id')
    assert sorted(anomalies.index) == ['B', 'C', 'D']
    assert anomalies.loc['B', 'rel_altitude_max_deviation'] == -20
    assert anomalies['timestamp_anomaly_frame'].notna().to_dict() == {'B': False, 'C': True, 'D': False}


@pytest.mark.parametrize('name', ['find_cut_video_issues', 'find_master_frames'])
def test_finders_plot_a_single_location_and_exit_1_without_flight_logs(name, tmp_path, monkeypatch):
    module = _tool(name)
    _flight_log(tmp_path / 'one' / '2022-10-04' / 'D1' / 'AM1' / 'A1.CSV')
    (tmp_path / 'none').mkdir()
    assert _run(module, monkeypatch, tmp_path, tmp_path / 'one', '-sv') == 0
    assert list((tmp_path / 'one').glob('*.pdf'))
    assert _run(module, monkeypatch, tmp_path, tmp_path / 'none') == 1


def _fixer(monkeypatch, recut_works=True):
    """Load the fixer with its commands replaced: a recut writes its output, 'geotrax batch' does nothing."""
    module = _tool('fix_timestamp_anomalies')
    commands = []

    def run(cmd, check):
        commands.append(cmd)
        if 'batch' not in cmd:
            Path(cmd[-1]).write_text('recut')
            if not recut_works:
                raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(module.subprocess, 'run', run)
    return module, commands


def test_fixer_cuts_only_clips_with_a_jump_and_never_overwrites_a_backup(processed, tmp_path, monkeypatch):
    _run(_tool('find_cut_video_issues'), monkeypatch, tmp_path, processed, '-s', '-f')
    listed = processed / 'flight_log_anomalies.csv'
    rows = pd.read_csv(listed)
    rows['timestamp_anomaly_frame'] = rows['timestamp_anomaly_frame'].fillna(5)
    pd.concat([rows, rows]).to_csv(listed, index=False)

    module, commands = _fixer(monkeypatch)
    assert _run(module, monkeypatch, tmp_path, listed) == 0
    session = processed / '2022-10-04' / 'D1' / 'AM1'
    assert {p.name for p in session.glob('*_original.*')} == {'C1_original.MP4', 'C1_original.CSV'}
    assert len(commands) == 4

    (session / 'C2.MP4').unlink()
    (session / 'C1.CSV').write_text('frame\n0\n')
    assert _run(module, monkeypatch, tmp_path, listed) == 0
    assert (session / 'C1_original.MP4').read_text() == 'video'
    assert len(commands) == 4


def test_fixer_restores_the_originals_when_a_recut_fails(processed, tmp_path, monkeypatch):
    _run(_tool('find_cut_video_issues'), monkeypatch, tmp_path, processed, '-s', '-f')
    module, _ = _fixer(monkeypatch, recut_works=False)
    assert _run(module, monkeypatch, tmp_path, processed / 'flight_log_anomalies.csv') == 1
    session = processed / '2022-10-04' / 'D1' / 'AM1'
    assert (session / 'C1.MP4').read_text() == 'video'
    assert (session / 'C1.CSV').exists()
    assert not list(session.glob('*_original.*'))


# --- cutting and merging videos -------------------------------------------------------------------

FPS = 30000 / 1001


@pytest.fixture(scope='module')
def clip(tmp_path_factory):
    """A 200-frame video at 29.97 fps with a keyframe every 50 frames, and its flight log."""
    path = tmp_path_factory.mktemp('clip') / 'clip.mp4'
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x32:rate=30000/1001', '-frames:v', '200',
         '-c:v', 'mpeg4', '-g', '50', '-sc_threshold', '1000000000', str(path)], check=True,
    )
    _flight_log(path.with_suffix('.csv'), n=200)
    return path


def _size(path):
    """Return (frames, width, height) of a video as OpenCV decodes it."""
    cap = cv2.VideoCapture(str(path))
    shapes = []
    while (read := cap.read())[0]:
        shapes.append(read[1].shape)
    cap.release()
    return len(shapes), shapes[0][1], shapes[0][0]


@needs_ffmpeg
@pytest.mark.parametrize(('start', 'frames'), [(0, 200), (49, 150), (50, 150), (51, 100), (100, 100), (150, 50)])
def test_recut_starts_at_the_first_keyframe_at_or_after_the_start(clip, start, frames, tmp_path, monkeypatch):
    output = tmp_path / 'cut.mp4'
    assert _run(_tool('recut_video_and_log'), monkeypatch, tmp_path, clip, '-s', start, '-e', -1, '-o', output) == 0
    assert _size(output)[0] == frames
    log = pd.read_csv(output.with_suffix('.csv'))
    assert len(log) == frames and log['frame'].iloc[0] == 0


@needs_ffmpeg
def test_recut_rotates_and_reports_what_it_cannot_cut(clip, tmp_path, monkeypatch):
    module = _tool('recut_video_and_log')
    output = tmp_path / 'cut.mp4'
    assert _run(module, monkeypatch, tmp_path, clip, '-s', 100, '-e', -1, '-r', 90, '-o', output) == 0
    assert _size(output) == (100, 32, 64)
    assert _run(module, monkeypatch, tmp_path, clip, '-s', 160, '-e', -1, '-o', tmp_path / 'late.mp4') == 1
    (tmp_path / 'cuts.txt').write_text('ten, 20')
    assert _run(module, monkeypatch, tmp_path, clip, tmp_path / 'cuts.txt', '-o', tmp_path / 'bad.mp4') == 1
    assert not (tmp_path / 'late.mp4').exists() and not (tmp_path / 'bad.mp4').exists()


def test_set_video_rotation_restores_the_video_when_ffmpeg_fails(tmp_path, monkeypatch):
    video = tmp_path / 'a.mp4'
    video.write_text('video')
    monkeypatch.setattr('geotrax.utils.file_utils.subprocess.run', lambda *a, **k: SimpleNamespace(returncode=1))
    assert not set_video_rotation(video, 90, logger)
    assert video.read_text() == 'video'
    assert [p.name for p in tmp_path.iterdir()] == ['a.mp4']


@needs_ffmpeg
def test_cutting_sessions_reports_failed_cuts_and_keeps_their_sources(clip, tmp_path, monkeypatch):
    cuts = {'good': '51, 150', 'late': '1, 51\n170, 190', 'malformed': '1, 51\nx, y'}
    for session, text in cuts.items():
        (tmp_path / 'data' / session).mkdir(parents=True)
        shutil.copy(clip, tmp_path / 'data' / session / '0_merged.mp4')
        (tmp_path / 'data' / session / '0_merged.txt').write_text(text)
    monkeypatch.setattr('builtins.input', lambda *_: 'y')
    assert _run(_tool('cut_merged_videos_and_logs'), monkeypatch, tmp_path, tmp_path / 'data', '--cleanup') == 1
    merged = {session: (tmp_path / 'data' / session / '0_merged.mp4').exists() for session in cuts}
    assert merged == {'good': False, 'late': True, 'malformed': True}
    videos = {session: sorted(p.name for p in (tmp_path / 'data' / session).glob('unknown*.mp4')) for session in cuts}
    assert videos == {'good': ['unknown1.mp4'], 'late': ['unknown1.mp4'], 'malformed': []}
    assert _size(tmp_path / 'data' / 'good' / 'unknown1.mp4')[0] == 99


def test_cut_logs_write_the_time_with_a_decimal_point():
    module = _tool('cut_merged_videos_and_logs')
    assert module.decimal_time('2022-10-04 07:05:41,512,074') == '2022-10-04 07:05:41.512074'
    assert module.decimal_time('2022-10-04 07:05:41.512') == '2022-10-04 07:05:41.512'


@pytest.mark.parametrize('earlier', [None, 'earlier merge'])
def test_failed_merge_leaves_no_partial_video_and_keeps_an_earlier_one(earlier, tmp_path, monkeypatch):
    module = _tool('merge_videos_and_logs')
    output = tmp_path / '0_merged.mp4'
    if earlier:
        output.write_text(earlier)

    def run(cmd, check):
        Path(cmd[-1]).write_text('partial')
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(module.subprocess, 'run', run)
    assert not module.merge_videos([tmp_path / 'a.mp4'], output, True, False, logger)
    assert [p.read_text() for p in tmp_path.iterdir()] == ([earlier] if earlier else [])


# --- annotations ----------------------------------------------------------------------------------

def test_annotator_uses_a_flat_ultralytics_config_as_it_is(tmp_path):
    module = _tool('annotate_frames')
    bundled, bundled_model, _ = module.load_detection_config('default', logger)
    flat, pipeline = tmp_path / 'flat.yaml', tmp_path / 'pipeline.yaml'
    flat.write_text('conf: 0.9\nbatch: 4\ntracker: botsort.yaml\n')
    pipeline.write_text('ultralytics:\n  conf: 0.9\nextraction:\n  class_rename: {0: automobile}\n')

    assert module.load_detection_config(flat, logger) == (
        {'conf': 0.9, 'batch': 4, 'tracker': 'botsort.yaml'}, bundled_model, None)
    assert module.load_detection_config(pipeline, logger) == (
        {**bundled, 'conf': 0.9}, bundled_model, {0: 'automobile'})
    with pytest.raises(SystemExit):
        module.load_detection_config(tmp_path / 'missing.yaml', logger)


def test_annotator_labels_classes_with_the_override(tmp_path, monkeypatch):
    module = _tool('annotate_frames')
    image = np.zeros((40, 80, 3), np.uint8)
    boxes = torch.tensor([[5, 5, 15, 15, 0.9, 0], [30, 5, 45, 20, 0.8, 1]])
    result = Results(image, path=str(tmp_path / 'images' / 'f0.jpg'), names={0: 'car', 1: 'bus'}, boxes=boxes)

    class Model:
        names = property(lambda self: {0: 'car', 1: 'bus'})

        def __call__(self, *args, **kwargs):
            return [result]

    monkeypatch.setattr(module, 'load_detector', lambda *_: Model())
    monkeypatch.setattr(module, 'resolve_model_path', lambda *_: Path('model.pt'))
    (tmp_path / 'images').mkdir()
    assert _run(module, monkeypatch, tmp_path, tmp_path / 'images', '-v', '-cn', '0=automobile') == 0
    assert result.names == {0: 'automobile', 1: '1'}
    assert len((tmp_path / 'pre-labels' / 'f0.txt').read_text().splitlines()) == 2


def test_annotator_exits_1_when_the_model_cannot_be_loaded():
    with pytest.raises(SystemExit) as e:
        _tool('annotate_frames').load_detector({'model': '/nonexistent/model.pt'}, logger)
    assert e.value.code == 1


@pytest.fixture
def labelled(tmp_path):
    """An image with two ground-truth boxes, the first of them also predicted."""
    for folder in ('images', 'labels', 'pre-labels'):
        (tmp_path / folder).mkdir()
    cv2.imwrite(str(tmp_path / 'images' / 'f0.jpg'), np.zeros((100, 200, 3), np.uint8))
    (tmp_path / 'labels' / 'f0.txt').write_text('0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n')
    (tmp_path / 'pre-labels' / 'f0.txt').write_text('0 0.51 0.5 0.1 0.1 0.93\n\n')
    return tmp_path


@pytest.mark.parametrize('flags', [(), ('-ca',)])
def test_center_error_reads_confidences_and_plots_classes_without_a_match(labelled, flags, monkeypatch):
    monkeypatch.setattr('matplotlib.pyplot.show', lambda: None)
    module = _tool('compute_bb_center_error')
    (labelled / 'images' / 'broken.jpg').write_text('not an image')
    assert _run(module, monkeypatch, labelled, labelled / 'images', '--save', *flags) == 0
    assert list(labelled.glob('error_distribution*.png'))


def test_center_error_exits_1_without_matches_or_images(labelled, monkeypatch):
    module = _tool('compute_bb_center_error')
    (labelled / 'pre-labels' / 'f0.txt').unlink()
    assert _run(module, monkeypatch, labelled, labelled / 'images') == 1
    assert _run(module, monkeypatch, labelled, labelled / 'images', '-ca') == 1
    (labelled / 'images' / 'f0.jpg').unlink()
    assert _run(module, monkeypatch, labelled, labelled / 'images') == 1


def test_annotation_counts_skip_blank_lines(tmp_path):
    (tmp_path / 'f0.txt').write_text('0 0.5 0.5 0.1 0.1\n\n1 0.5 0.5 0.1 0.1\n')
    module = _tool('find_max_annotations')
    assert module.find_max_annotations(tmp_path, 1, None)[0][1] == 2
    assert module.find_max_annotations(tmp_path, 1, [1])[0][1] == 1


def test_save_frame_reports_an_image_that_was_not_written(tmp_path):
    module = _tool('sample_frames')
    frame = np.zeros((4, 4, 3), np.uint8)
    assert module.save_frame(frame, tmp_path / 'a.png', logger)
    assert not module.save_frame(frame, tmp_path / 'missing' / 'a.png', logger)


# --- trackers -------------------------------------------------------------------------------------

@pytest.mark.parametrize('suffix', ['.MP4', '.mp4', '.mov'])
def test_compare_tracking_finds_videos_of_any_supported_format(suffix, tmp_path):
    (tmp_path / f'A1{suffix}').touch()
    for tracker in ('botsort', 'bytetrack'):
        (tmp_path / f'results_{tracker}').mkdir()
        rows = np.array([[frame, vehicle, *[1.0] * 12] for vehicle in (1, 2) for frame in range(3 + vehicle)])
        np.savetxt(tmp_path / f'results_{tracker}' / 'A1.txt', rows, delimiter=',')
    args = argparse.Namespace(input=tmp_path, trackers=['botsort', 'bytetrack'], show=False, save=False)
    module = _tool('compare_tracking')
    module.compare_tracks(args, setup_logger('compare_tracking'))


# --- orthophotos ----------------------------------------------------------------------------------

def _geotiff(path, tiepoint):
    """Write a tiled 512 x 512 GeoTIFF whose pixel value grows with its column, with the given tiepoint."""
    image = np.zeros((512, 512, 3), np.uint8)
    image[..., 0] = np.arange(512) // 2
    tifffile.imwrite(path, image, tile=(128, 128), photometric='rgb', extratags=[
        (33550, 'd', 3, (1e-6, 1e-6, 0.0), True), (33922, 'd', 6, tiepoint, True)])


@pytest.mark.parametrize('raster', [(0, 0), (100, 50)])
def test_ortho_cutout_honours_the_raster_position_of_the_tiepoint(raster, tmp_path):
    lng, lat = 126.0 + raster[0] * 1e-6, 37.0 - raster[1] * 1e-6
    _geotiff(tmp_path / 'ortho.tif', (*raster, 0.0, lng, lat, 0.0))
    (tmp_path / 'locations.json').write_text(json.dumps({'A': [37.0 - 256.5e-6, 126.0 + 200.5e-6]}))
    _tool('subset_orthophoto').process_ortho(
        tmp_path / 'ortho.tif', tmp_path / 'out', tmp_path / 'locations.json', 100, 1.0, logger)
    assert np.loadtxt(tmp_path / 'out' / 'A_center.txt').tolist() == [200, 256]
    assert np.loadtxt(tmp_path / 'out' / 'ortho_parameters.txt') == pytest.approx([126.0, 37.0, 1e-6, -1e-6])
    cutout = cv2.imread(str(tmp_path / 'out' / 'A.png'))
    assert cutout.shape == (100, 100, 3) and cutout[0, 0, 2] == 150 // 2


def test_ortho_crop_may_end_at_the_image_border(tmp_path):
    _geotiff(tmp_path / 'ortho.tif', (0, 0, 0.0, 126.0, 37.0, 0.0))
    module = _tool('subset_orthophoto')
    with tifffile.TiffFile(tmp_path / 'ortho.tif') as tif:
        assert module.get_tiled_crop(tif.pages[0], 412, 412, 100, 100)[0, -1, 0] == 511 // 2
        with pytest.raises(ValueError):
            module.get_tiled_crop(tif.pages[0], 413, 412, 100, 100)


def test_ortho_cutout_needs_its_paths(tmp_path, monkeypatch):
    assert _run(_tool('subset_orthophoto'), monkeypatch, tmp_path) == 2


def test_merging_skips_sidecar_files_and_an_abandoned_merge(tmp_path):
    module = _tool('merge_videos_and_logs')
    for name in ('DJI_1.MP4', '._DJI_1.MP4', 'merged.MP4', '.merged.tmp.MP4'):
        (tmp_path / name).touch()
    assert [p.name for p in sorted(tmp_path.iterdir()) if module._is_input_video(p, '.mp4', 'merged')] == ['DJI_1.MP4']


@pytest.mark.parametrize('dataset', ['.', 'DATASET'])
def test_checking_a_dataset_skips_sidecar_files(tmp_path, dataset):
    folder = tmp_path / dataset
    folder.mkdir(exist_ok=True)
    for name in ('2022-10-07_A_AM1.csv', '._2022-10-07_A_AM1.csv'):
        (folder / name).touch()
    files = _tool('check_dataset').determine_files_to_process(tmp_path, logger)
    assert [f.name for f in files] == ['2022-10-07_A_AM1.csv']
