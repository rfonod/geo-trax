# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the registration accuracy report (accuracy.py)."""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from geotrax.accuracy import (
    CLASS_COLORS,
    DISTANCE_LIMITS_M,
    TABLE_NAME,
    TYPICAL_OFFSETS_M,
    class_labels,
    frame_outline,
    parse_cli_args,
    report_accuracy,
    scale_bar_length,
)
from geotrax.georeference import compute_file_hash, compute_hash, ortho2local, write_registration_cache
from geotrax.utils.registration import PlanarModel, Registration

ORTHO_PARAMS = (126.63, 37.4, 1.13e-6, -9.0e-7, 0.0, 0.0)
"""A north-up orthophoto of about 0.1 m per pixel in Songdo."""

ORTHO_SIZE = (1200, 900)
FRAME_SIZE = (1000, 600)
SHIFT = np.array([100.0, 150.0])

logger = logging.getLogger('test_accuracy')


def _write_location(ortho_folder, location_id, inliers, segmentation=True, road_note=''):
    """Write an orthophoto, its parameters, a road along its middle, a master frame, and a cached registration.

    The master frame is shown at the orthophoto's scale, displaced by SHIFT.
    """
    master_folder = ortho_folder / 'master_frames'
    segmentation_folder = ortho_folder / 'segmentations'
    for folder in (master_folder, segmentation_folder):
        folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ord(location_id))
    master_frame = rng.integers(0, 255, (*FRAME_SIZE[::-1], 3), dtype=np.uint8)
    cv2.imwrite(str(master_folder / f'{location_id}.png'), master_frame)
    cv2.imwrite(str(ortho_folder / f'{location_id}.png'), rng.integers(0, 255, ORTHO_SIZE[::-1], dtype=np.uint8))
    np.savetxt(ortho_folder / f'{location_id}.txt', np.array(ORTHO_PARAMS)[None], fmt='%.12g')
    if segmentation:
        pd.DataFrame(
            {
                'Section': ['N1'],
                'Lane': [1],
                'tlx': [0],
                'tly': [400],
                'blx': [0],
                'bly': [500],
                'brx': [1200],
                'bry': [500],
                'trx': [1200],
                'try': [400],
            }
        ).to_csv(segmentation_folder / f'{location_id}.csv', index=False)
    homography = np.array([[1.0, 0.0, SHIFT[0]], [0.0, 1.0, SHIFT[1]], [0.0, 0.0, 1.0]])
    model = PlanarModel(homography, 0.0, 0.0, *FRAME_SIZE)
    src = np.asarray(inliers, dtype=np.float64)
    registration = Registration(
        model, 'guided', (10, 10), 5, 5, len(src), len(src), 0.0, src, src + SHIFT, road_note=road_note
    )
    write_registration_cache(
        master_folder / f'{location_id}_registration.json',
        registration,
        {'ortho': compute_file_hash(ortho_folder / f'{location_id}.png'), 'master': compute_hash(master_frame)},
        (FRAME_SIZE[1], FRAME_SIZE[0], 3),
        logger,
    )
    return master_folder / f'{location_id}_registration.json'


def _spread(step=50):
    """Inliers all over the master frame."""
    x, y = np.meshgrid(np.arange(0, FRAME_SIZE[0] + 1, step), np.arange(0, FRAME_SIZE[1] + 1, step))
    return np.column_stack((x.ravel(), y.ravel()))


def _run(*argv):
    args = parse_cli_args([str(a) for a in argv])
    report_accuracy(args, logger)


def _table(folder):
    return pd.read_csv(folder / TABLE_NAME).set_index('Location')


def _shares(row):
    return row[[column for column in row.index if column.startswith('Share_')]].to_numpy(dtype=float)


def _metres(points):
    points = np.asarray(points, dtype=float)
    return np.column_stack(ortho2local(points[:, 0], points[:, 1], ORTHO_PARAMS, 'epsg:4326', 'epsg:5186'))


def test_every_distance_class_has_a_label_a_color_and_an_offset():
    assert len(class_labels()) == len(CLASS_COLORS) == len(TYPICAL_OFFSETS_M) == len(DISTANCE_LIMITS_M) + 1
    assert class_labels()[0] == '0-5 m' and class_labels()[-1] == 'over 50 m'
    assert list(TYPICAL_OFFSETS_M) == sorted(TYPICAL_OFFSETS_M)


def test_report_covers_every_location_of_an_orthophoto_folder(tmp_path):
    _write_location(tmp_path, 'A', _spread(), road_note='fitted to 63 inliers on the road')
    _write_location(tmp_path, 'B', _spread())
    _run(tmp_path)
    results = tmp_path / 'master_frames' / 'results'
    assert sorted(p.name for p in results.iterdir()) == ['A_accuracy.png', 'B_accuracy.png', TABLE_NAME]
    assert min(cv2.imread(str(results / 'A_accuracy.png')).shape[:2]) > 500
    table = _table(results)
    assert list(table.index) == ['A', 'B']
    row = table.loc['A']
    assert row['Area'] == 'road' and row['Inliers'] == len(_spread())
    assert row['Fit'] == 'fitted to 63 inliers on the road' and table.loc['B', 'Fit'] == 'guided'
    assert row['RMS_Residual_m'] == 0.0
    assert _shares(row) == pytest.approx([1, 0, 0, 0, 0])


def test_shares_follow_the_distance_from_the_inliers_along_the_road(tmp_path):
    """With inliers at the left end of the road only, the classes are bands of known length along it."""
    y = np.arange(250, 351, 5)
    source = _write_location(tmp_path, 'A', np.column_stack((np.zeros(len(y)), y)))
    _run(source, '--set', 'road_margin_m=0')
    row = _table(source.parent / 'results').loc['A']
    ends = _metres([[100, 450], [1100, 450]])
    length = np.linalg.norm(ends[1] - ends[0])
    expected = np.diff(np.minimum([0, *DISTANCE_LIMITS_M, np.inf], length)) / length
    assert length > 60
    assert _shares(row) == pytest.approx(expected, abs=0.01)
    assert _shares(row).sum() == pytest.approx(1, abs=1e-3)
    assert row['Max_Distance_m'] == pytest.approx(length, abs=0.3)


def test_without_a_segmentation_file_the_whole_visible_frame_counts(tmp_path):
    source = _write_location(tmp_path, 'A', _spread(), segmentation=False)
    _run(source)
    row = _table(source.parent / 'results').loc['A']
    assert row['Area'] == 'frame' and np.isnan(row['Inliers_On_Road'])


@pytest.mark.parametrize('replaced', ['A.png', 'master_frames/A.png'])
def test_a_location_with_a_replaced_image_fails_without_stopping_the_others(tmp_path, caplog, replaced):
    _write_location(tmp_path, 'A', _spread())
    _write_location(tmp_path, 'B', _spread())
    cv2.imwrite(str(tmp_path / replaced), np.zeros((*ORTHO_SIZE[::-1], 3), dtype=np.uint8))
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as error:
        _run(tmp_path)
    assert error.value.code == 1
    assert f"{Path(replaced)}' has changed since" in caplog.text
    assert list(_table(tmp_path / 'master_frames' / 'results').index) == ['B']


def test_a_location_without_orthophoto_files_does_not_stop_the_others(tmp_path):
    _write_location(tmp_path, 'A', _spread())
    _write_location(tmp_path, 'B', _spread())
    (tmp_path / 'A.txt').unlink()
    with pytest.raises(SystemExit):
        _run(tmp_path)
    assert list(_table(tmp_path / 'master_frames' / 'results').index) == ['B']


@pytest.mark.parametrize('content', ['', '{"format_version": 0}', '{"format_version": 1}'])
def test_unusable_registrations_are_refused(tmp_path, content):
    source = _write_location(tmp_path, 'A', _spread())
    source.write_text(content)
    with pytest.raises(SystemExit):
        _run(source)
    assert not (source.parent / 'results' / TABLE_NAME).exists()


def test_registration_without_inliers_is_refused(tmp_path, caplog):
    source = _write_location(tmp_path, 'A', _spread())
    content = json.loads(source.read_text())
    source.write_text(json.dumps({**content, 'inliers_master': [], 'inliers_ortho': []}))
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit):
        _run(source)
    assert 'holds no inliers' in caplog.text


def test_inputs_without_registrations_exit(tmp_path, caplog):
    (tmp_path / 'A.txt').write_text('1,0,0,0,1,0,0,0,1')
    for source in (tmp_path, tmp_path / 'A.txt', tmp_path / 'missing'):
        with pytest.raises(SystemExit):
            _run(source)
    assert '--no-geo-refine' in caplog.text


def test_far_road_is_warned_about(tmp_path, caplog):
    source = _write_location(tmp_path, 'A', _spread()[:3])
    with caplog.at_level(logging.WARNING):
        _run(source)
    assert 'over 25 m from the nearest inlier' in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _run(source, '--set', 'warn_far_share=1.0')
    assert 'nearest inlier' not in caplog.text


def test_folders_and_output_can_be_given(tmp_path):
    source = _write_location(tmp_path / 'ortho', 'A', _spread())
    moved = tmp_path / 'elsewhere' / source.name
    moved.parent.mkdir()
    source.rename(moved)
    segmentations = (tmp_path / 'ortho' / 'segmentations').rename(tmp_path / 'lanes')
    _run(moved, '-orf', tmp_path / 'ortho', '-osf', segmentations, '-of', tmp_path / 'reports')
    assert _table(tmp_path / 'reports').loc['A', 'Area'] == 'road'


def test_frame_outline_follows_the_lens_distortion():
    straight = frame_outline(PlanarModel(np.eye(3), 0.0, 0.0, *FRAME_SIZE))
    assert straight.min(axis=0) == pytest.approx([0, 0]) and straight.max(axis=0) == pytest.approx(FRAME_SIZE)
    top = frame_outline(PlanarModel(np.eye(3), -0.05, 0.0, *FRAME_SIZE), samples=50)[:50]
    assert np.ptp(top[:, 1]) > 5


@pytest.mark.parametrize('width_m, length', [(213, 50), (45, 10), (3, 1)])
def test_scale_bar_is_a_round_length_below_a_quarter_of_the_map(width_m, length):
    assert scale_bar_length(width_m) == length


def test_an_unreadable_file_of_one_location_does_not_stop_the_others(tmp_path, caplog):
    _write_location(tmp_path, 'A', _spread())
    _write_location(tmp_path, 'B', _spread())
    (tmp_path / 'segmentations' / 'A.csv').write_text('')
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path)
    assert exc.value.code == 1
    assert list(_table(tmp_path / 'master_frames' / 'results').index) == ['B']


def test_a_linked_master_frames_folder_uses_the_orthophotos_next_to_the_link(tmp_path):
    _write_location(tmp_path / 'shared', 'A', _spread())
    project = tmp_path / 'ORTHOPHOTOS'
    project.mkdir()
    for path in list((tmp_path / 'shared').iterdir()):
        if path.name != 'master_frames':
            path.rename(project / path.name)
    (project / 'master_frames').symlink_to(tmp_path / 'shared' / 'master_frames', target_is_directory=True)
    _run(project)
    assert list(_table(project / 'master_frames' / 'results').index) == ['A']


def test_a_link_from_elsewhere_still_finds_the_orthophotos_of_its_target(tmp_path):
    _write_location(tmp_path / 'ORTHOPHOTOS', 'A', _spread())
    (tmp_path / 'work').mkdir()
    link = tmp_path / 'work' / 'frames'
    link.symlink_to(tmp_path / 'ORTHOPHOTOS' / 'master_frames', target_is_directory=True)
    _run(link)
    assert list(_table(link / 'results').index) == ['A']


def test_macos_sidecar_files_are_no_registrations(tmp_path):
    cache = _write_location(tmp_path, 'A', _spread())
    cache.with_name(f'._{cache.name}').write_bytes(b'\x00\x05\x16\x07')
    _run(tmp_path)
    assert list(_table(cache.parent / 'results').index) == ['A']
