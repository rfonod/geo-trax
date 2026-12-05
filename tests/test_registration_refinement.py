# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the refined registration: radial model, guided matching, refit, coverage, cache and outputs."""

import argparse
import json
import logging
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from geotrax import georeference
from geotrax.georeference import (
    add_georeferencing_args,
    compute_refinement_hash,
    get_master_to_ortho_registration,
    read_registration_cache,
    report_track_coverage,
    save_homography,
    validate_refinement_config,
    write_registration_cache,
)
from geotrax.utils.config_utils import load_config
from geotrax.utils.registration import (
    MAX_RADIAL_SHIFT,
    PlanarModel,
    Registration,
    _choose_radial,
    estimate_registration,
    fit_planar_model,
    guided_matches,
    inlier_coverage,
    project,
    undistort_points,
)

logger = logging.getLogger(__name__)

WIDTH, HEIGHT = 800, 450
TRUE_H = np.array([[0.95, -0.08, 120.0], [0.08, 0.95, 140.0], [0.0, 0.0, 1.0]])


def _textured(shape, seed=0):
    rng = np.random.default_rng(seed)
    noise = (rng.random(shape) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(noise, (0, 0), 2.0)
    stretched = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)


def _render_source(dst_img, model):
    """The source frame whose pixel p shows dst_img at model.apply(p)."""
    xs, ys = np.meshgrid(np.arange(model.width, dtype=np.float64), np.arange(model.height, dtype=np.float64))
    mapped = model.apply(np.column_stack((xs.ravel(), ys.ravel())))
    map_x = mapped[:, 0].reshape(model.height, model.width).astype(np.float32)
    map_y = mapped[:, 1].reshape(model.height, model.width).astype(np.float32)
    return cv2.remap(dst_img, map_x, map_y, cv2.INTER_LINEAR)


@pytest.fixture(scope='module')
def destination():
    return _textured((900, 1200))


def _matching():
    matching = load_config('default', logger)['georef']['matching']
    return {**matching, 'max_features': 20000}


REFINEMENT = {'enabled': True, 'search_radii_pct': [1.5, 0.75, 0.375], 'guided_ratio': 0.8, 'threshold_px': None}


def test_undistort_without_coefficients_is_the_identity():
    points = np.array([[0.0, 0.0], [400.0, 225.0], [799.0, 449.0]])
    np.testing.assert_array_equal(undistort_points(points, 0.0, 0.0, WIDTH, HEIGHT), points)


def test_undistort_follows_the_documented_model():
    points = np.array([[400.0, 225.0], [800.0, 225.0], [0.0, 0.0]])
    result = undistort_points(points, -0.05, 0.01, WIDTH, HEIGHT)
    np.testing.assert_allclose(result[0], [400.0, 225.0])
    np.testing.assert_allclose(result[1], [400.0 + 400.0 * (1 - 0.05 + 0.01), 225.0])
    q = np.array([-1.0, -225.0 / 400.0])
    r2 = (q ** 2).sum()
    np.testing.assert_allclose(result[2], [400.0, 225.0] + 400.0 * q * (1 - 0.05 * r2 + 0.01 * r2 ** 2))


def test_planar_model_without_distortion_is_the_homography():
    model = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    points = np.array([[10.0, 20.0], [700.0, 400.0]])
    np.testing.assert_allclose(model.apply(points), project(TRUE_H, points))
    assert not model.has_distortion
    assert model.corner_shift() == 0.0


def test_planar_model_composition_and_scale():
    model = PlanarModel(TRUE_H, -0.03, 0.0, WIDTH, HEIGHT)
    outer = np.array([[2.0, 0.0, 5.0], [0.0, 2.0, -3.0], [0.0, 0.0, 1.0]])
    points = np.array([[10.0, 20.0], [700.0, 400.0]])
    np.testing.assert_allclose(model.then(outer).apply(points), project(outer, model.apply(points)))
    assert model.then(outer).local_scale() == pytest.approx(2 * model.local_scale(), rel=1e-6)
    assert model.then(outer).local_scale() > 0


def test_fit_recovers_homography_and_radial_term_despite_outliers():
    rng = np.random.default_rng(1)
    truth = PlanarModel(TRUE_H, -0.04, 0.01, WIDTH, HEIGHT)
    src = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(600, 2))
    dst = truth.apply(src) + rng.normal(0, 0.3, size=(600, 2))
    dst[:60] += rng.uniform(-80, 80, size=(60, 2))
    fitted = fit_planar_model(src, dst, PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT), True, 1.0)
    assert fitted.corner_shift() == pytest.approx(truth.corner_shift(), abs=0.002)
    grid = np.array([[x, y] for x in (0, 400, 800) for y in (0, 225, 450)], dtype=float)
    assert np.abs(fitted.apply(grid) - truth.apply(grid)).max() < 0.5


def test_guided_matching_finds_the_true_partner_among_neighbours():
    rng = np.random.default_rng(2)
    model = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    src_pts = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(300, 2))
    src_desc = rng.random((300, 32)).astype(np.float32)
    true_dst = model.apply(src_pts)
    distractors = true_dst[:, None, :] + rng.normal(0, 4, size=(300, 3, 2))
    dst_pts = np.vstack([true_dst, distractors.reshape(-1, 2)])
    dst_desc = np.vstack([src_desc + rng.normal(0, 0.01, src_desc.shape).astype(np.float32),
                          rng.random((900, 32)).astype(np.float32)])
    src_idx, dst_idx = guided_matches(src_pts, src_desc, dst_pts, dst_desc, model, radius=20.0, ratio=0.8)
    assert len(src_idx) > 280
    np.testing.assert_array_equal(src_idx, dst_idx)


def test_guided_matching_uses_hamming_distance_for_binary_descriptors():
    rng = np.random.default_rng(3)
    model = PlanarModel(np.eye(3), 0.0, 0.0, WIDTH, HEIGHT)
    src_pts = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(50, 2))
    src_desc = rng.integers(0, 256, size=(50, 32), dtype=np.uint8)
    dst_pts = np.vstack([src_pts, src_pts + 2.0])
    dst_desc = np.vstack([src_desc, rng.integers(0, 256, size=(50, 32), dtype=np.uint8)])
    src_idx, dst_idx = guided_matches(src_pts, src_desc, dst_pts, dst_desc, model, radius=10.0, ratio=0.8)
    assert len(src_idx) == 50
    np.testing.assert_array_equal(src_idx, dst_idx)


def test_coverage_of_a_spread_and_a_clustered_set():
    xs, ys = np.meshgrid(np.linspace(1, WIDTH - 1, 30), np.linspace(1, HEIGHT - 1, 20))
    spread = inlier_coverage(np.column_stack((xs.ravel(), ys.ravel())), WIDTH, HEIGHT)
    assert spread['hull_share'] > 0.95 and spread['cell_share'] == 1.0
    corner = inlier_coverage(np.column_stack((xs.ravel(), ys.ravel())) * 0.3, WIDTH, HEIGHT)
    assert corner['hull_share'] < 0.1 and corner['cell_share'] < 0.2
    assert inlier_coverage(np.empty((0, 2)), WIDTH, HEIGHT) == {'hull_share': 0.0, 'cell_share': 0.0}


@pytest.mark.parametrize('mode', ['estimate', 'auto'])
def test_registration_recovers_a_known_lens_distortion(destination, mode):
    truth = PlanarModel(TRUE_H, -0.05, 0.0, WIDTH, HEIGHT)
    source = _render_source(destination, truth)
    reg = estimate_registration(source, destination, logger, REFINEMENT, {'mode': mode}, **_matching())
    assert reg.method == 'guided'
    assert reg.model.k1 == pytest.approx(-0.05, abs=0.006)
    grid = np.array([[x, y] for x in (40, 400, 760) for y in (30, 225, 420)], dtype=float)
    assert np.abs(reg.model.apply(grid) - truth.apply(grid)).max() < 1.0
    assert reg.inliers > reg.magsac_inliers


def test_auto_mode_drops_the_radial_term_for_an_undistorted_camera(destination):
    truth = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    source = _render_source(destination, truth)
    reg = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'auto'}, **_matching())
    assert not reg.model.has_distortion
    assert reg.radial_note.startswith('radial term dropped')


def test_refinement_off_returns_stabilos_estimate(destination):
    truth = PlanarModel(TRUE_H, -0.05, 0.0, WIDTH, HEIGHT)
    source = _render_source(destination, truth)
    reg = estimate_registration(source, destination, logger, {'enabled': False}, {'mode': 'none'}, **_matching())
    assert reg.method == 'magsac' and not reg.model.has_distortion
    assert reg.inliers == reg.magsac_inliers


def test_distortion_needs_refinement(destination, caplog):
    source = _render_source(destination, PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT))
    with caplog.at_level(logging.WARNING):
        reg = estimate_registration(source, destination, logger, {'enabled': False}, {'mode': 'auto'}, **_matching())
    assert not reg.model.has_distortion
    assert 'only with refinement enabled' in caplog.text


def test_registration_removes_the_destination_cameras_distortion(destination):
    """reference -> master: the result maps to undistorted master pixels."""
    master = PlanarModel(TRUE_H, -0.04, 0.0, WIDTH, HEIGHT)
    master_img = _render_source(destination, master)
    reference_in_master = np.array([[1.0, 0.02, -15.0], [-0.02, 1.0, 10.0], [0.0, 0.0, 1.0]])
    reference_model = PlanarModel(reference_in_master, 0.0, 0.0, WIDTH, HEIGHT)
    xs, ys = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    undistorted_master = reference_model.apply(np.column_stack((xs.ravel(), ys.ravel())))
    ortho_pts = project(TRUE_H, undistorted_master)
    reference_img = cv2.remap(destination, ortho_pts[:, 0].reshape(HEIGHT, WIDTH).astype(np.float32),
                              ortho_pts[:, 1].reshape(HEIGHT, WIDTH).astype(np.float32), cv2.INTER_LINEAR)
    reg = estimate_registration(reference_img, master_img, logger, REFINEMENT, {'mode': 'none'}, dst_model=master,
                                **_matching())
    grid = np.array([[x, y] for x in (60, 400, 740) for y in (40, 225, 410)], dtype=float)
    assert np.abs(reg.model.apply(grid) - reference_model.apply(grid)).max() < 1.0


def test_unknown_distortion_mode_is_rejected():
    with pytest.raises(ValueError, match='Unknown distortion mode'):
        estimate_registration(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8), logger,
                              REFINEMENT, {'mode': 'sometimes'})
    with pytest.raises(SystemExit):
        validate_refinement_config({'distortion': {'mode': 'sometimes'}}, logger)


def test_implausible_radial_term_is_dropped(caplog):
    plain = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    wild = PlanarModel(TRUE_H, -0.5, 0.0, WIDTH, HEIGHT)
    points = np.random.default_rng(4).uniform([0, 0], [WIDTH, HEIGHT], size=(50, 2))
    with caplog.at_level(logging.WARNING):
        model, *_ = _choose_radial(plain, points, plain.apply(points), wild, points, wild.apply(points), 'estimate',
                                   {}, 3.0, logger)
    assert model is plain
    assert wild.corner_shift() > MAX_RADIAL_SHIFT
    assert 'not a plausible lens' in caplog.text


def _registration():
    rng = np.random.default_rng(5)
    model = PlanarModel(TRUE_H, -0.02, 0.003, WIDTH, HEIGHT)
    src = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(40, 2))
    return Registration(model, 'guided', (100, 200), 30, 60, 40, 80, 0.8, src, model.apply(src), 'radial term kept')


def test_registration_cache_round_trip_and_staleness(tmp_path):
    filepath = tmp_path / 'A_registration.json'
    hashes = {'master': 'm', 'ortho': 'o', 'matching': 'x', 'refinement': 'r'}
    reg = _registration()
    write_registration_cache(filepath, reg, hashes, (HEIGHT, WIDTH, 3), logger)

    model, inliers = read_registration_cache(filepath, hashes, logger)
    assert (model.k1, model.k2, model.width, model.height) == (reg.model.k1, reg.model.k2, WIDTH, HEIGHT)
    np.testing.assert_allclose(model.homography, reg.model.homography)
    np.testing.assert_allclose(inliers, reg.dst_inliers, atol=0.01)

    assert read_registration_cache(filepath, {**hashes, 'refinement': 'changed'}, logger) is None
    content = json.loads(filepath.read_text())
    filepath.write_text(json.dumps({**content, 'format_version': 0}))
    assert read_registration_cache(filepath, hashes, logger) is None
    filepath.write_text('{torn')
    assert read_registration_cache(filepath, hashes, logger) is None


def test_refined_registration_leaves_a_legacy_cache_untouched(tmp_path):
    folder = tmp_path / 'master_frames'
    folder.mkdir()
    legacy = folder / 'A.txt'
    legacy.write_text('1,0,0,0,1,0,0,0,1\n\n# Hash of the master frame\nHash: abc\n')
    (tmp_path / 'A.png').write_bytes(b'not really a png')
    master = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    config = load_config('default', logger)['georef']
    with patch.object(georeference, 'compute_registration', return_value=_registration()), \
            patch.object(georeference, 'get_orthophoto', return_value=np.zeros((10, 10, 3), np.uint8)):
        model, inliers = get_master_to_ortho_registration(master, tmp_path, None, 'A', False, config, logger)
        cached = get_master_to_ortho_registration(master, tmp_path, None, 'A', False, config, logger)
    assert legacy.read_text().startswith('1,0,0,0,1,0,0,0,1')
    assert (folder / 'A_registration.json').exists()
    assert model.has_distortion and cached[0].k1 == model.k1
    assert len(inliers) == 40


def test_refinement_hash_ignores_the_coverage_thresholds():
    config = load_config('default', logger)['georef']
    changed = {**config, 'coverage': {**config['coverage'], 'warn_hull_share': 0.9}}
    assert compute_refinement_hash(changed) == compute_refinement_hash(config)
    changed = {**config, 'distortion': {**config['distortion'], 'mode': 'none'}}
    assert compute_refinement_hash(changed) != compute_refinement_hash(config)


def test_saved_transform_keeps_a_loadable_homography_and_records_the_distortion(tmp_path):
    source = tmp_path / 'video.mp4'
    model = PlanarModel(TRUE_H, -0.02, 0.003, WIDTH, HEIGHT)
    save_homography(source, model, logger)
    filepath = tmp_path / 'results' / 'video_geo_transf.txt'
    lines = filepath.read_text().splitlines()
    np.testing.assert_allclose(np.array(lines[0].split(','), dtype=float).reshape(3, 3), TRUE_H)
    np.testing.assert_allclose(np.loadtxt(filepath, delimiter=',').reshape(3, 3), TRUE_H)
    assert 'k1=-0.02' in lines[1]

    save_homography(source, PlanarModel(TRUE_H), logger)
    assert len(filepath.read_text().splitlines()) == 1


def test_track_coverage_share(caplog):
    inliers = np.array([[0.0, 0.0], [10.0, 0.0]])
    x = np.array([0.0, 5.0, 100.0, np.nan])
    y = np.array([0.0, 0.0, 0.0, 0.0])
    georeference._coverage_warnings_issued.clear()
    with patch.object(georeference, 'ortho2local', side_effect=lambda a, b, *_: (a, b)), \
            caplog.at_level(logging.INFO):
        shares = report_track_coverage(x, y, {'master -> ortho': inliers, 'cached': None}, (), '', '', 'A',
                                       {'max_distance_m': 25.0, 'warn_far_share': 0.2}, logger)
    assert shares == {'master -> ortho': pytest.approx(1 / 3)}
    assert 'extrapolated' in caplog.text
    assert 'not checked' in caplog.text


def test_refinement_cli_flags():
    parser = argparse.ArgumentParser()
    paths = add_georeferencing_args(parser)
    assert parser.parse_args([]).geo_refine is None
    assert parser.parse_args(['--no-geo-refine']).geo_refine is False
    assert parser.parse_args(['--geo-distortion', 'estimate']).geo_distortion == 'estimate'
    with pytest.raises(SystemExit):
        parser.parse_args(['--geo-distortion', 'sometimes'])
    assert paths['geo_refine'].path == 'georef.refinement.enabled'
    assert paths['geo_distortion'].path == 'georef.distortion.mode'
