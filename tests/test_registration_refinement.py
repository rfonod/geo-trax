# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the refined registration: radial model, guided matching, refit, coverage, cache and outputs."""

import argparse
import json
import logging
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest

from geotrax import georeference
from geotrax.georeference import (
    add_georeferencing_args,
    compute_refinement_hash,
    get_master_to_ortho_registration,
    get_road_region,
    read_registration_cache,
    report_track_coverage,
    save_homography,
    validate_refinement_config,
    write_registration_cache,
)
from geotrax.utils import registration
from geotrax.utils.config_utils import load_config
from geotrax.utils.registration import (
    MAX_RADIAL_SHIFT,
    PlanarModel,
    Registration,
    _choose_radial,
    _features_beside_bare_road,
    _truncated_score,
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


def _scene_with_rooftops(destination, truth):
    """A cross of roads spanning the frame; everything beside it is displaced outwards, like tall buildings.

    Returns the source image and the function telling which destination positions lie on the road.
    """
    centre = np.array([WIDTH / 2, HEIGHT / 2])

    def on_road(points):
        relative = np.abs(project(np.linalg.inv(TRUE_H), points) - centre)
        return (relative[:, 0] < 70) | (relative[:, 1] < 60)

    xs, ys = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    pixels = np.column_stack((xs.ravel(), ys.ravel()))
    mapped = truth.apply(pixels)
    roofs = truth.apply(centre + (pixels - centre) * 0.985)
    mapped = np.where(on_road(mapped)[:, None], mapped, roofs)
    maps = [mapped[:, i].reshape(HEIGHT, WIDTH).astype(np.float32) for i in (0, 1)]
    return cv2.remap(destination, *maps, cv2.INTER_LINEAR), on_road


def test_fit_to_road_features_ignores_the_parallax_of_rooftops(destination):
    truth = PlanarModel(TRUE_H, -0.05, 0.0, WIDTH, HEIGHT)
    source, on_road = _scene_with_rooftops(destination, truth)
    everything = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'auto'}, **_matching())
    road = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'auto'}, on_road=on_road,
                                 **_matching())
    ends = np.array([[15, 225], [785, 225], [400, 15], [400, 435], [400, 225]], dtype=float)

    def error(reg):
        return np.linalg.norm(reg.model.apply(ends) - truth.apply(ends), axis=1).max()

    assert error(road) < 1.0 < error(everything)
    assert road.model.k1 == pytest.approx(-0.05, abs=0.01)
    assert road.road_note.startswith('fitted to') and road.road_note in road.stats_text(('master', 'ortho'))
    assert everything.road_note == ''


def _long_road(points):
    """Whether destination positions lie on a road 140 px wide along the whole frame."""
    return np.abs(project(np.linalg.inv(TRUE_H), points)[:, 1] - HEIGHT / 2) < 70


def test_features_beside_a_bare_road_are_found_within_reach_of_it():
    model = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    xs, ys = np.meshgrid(np.arange(5, WIDTH, 10.0), np.arange(5, HEIGHT, 10.0))
    frame = np.column_stack((xs.ravel(), ys.ravel()))
    keypoints = model.apply(frame)
    inliers = frame[_long_road(keypoints)]
    reach = registration.ROAD_REACH * WIDTH

    beside, bare = _features_beside_bare_road(keypoints, model, _long_road, inliers)
    assert bare == 0.0 and not beside.any()

    beside, bare = _features_beside_bare_road(keypoints, model, _long_road, inliers[inliers[:, 0] < 400])
    assert bare == pytest.approx((WIDTH - 400 - reach) / WIDTH, abs=0.03)
    assert frame[beside, 0].min() == pytest.approx(400, abs=20)
    assert beside[(frame[:, 0] > 400 + reach) & (np.abs(frame[:, 1] - HEIGHT / 2) < 70 + 0.9 * reach)].all()

    beside, bare = _features_beside_bare_road(keypoints, model, _long_road, np.empty((0, 2)))
    assert bare == 1.0 and beside.any()
    beside, bare = _features_beside_bare_road(keypoints, model, lambda points: np.zeros(len(points), bool), inliers)
    assert bare == 0.0 and not beside.any()


def test_plain_stretch_of_road_is_fitted_through_the_features_beside_it(destination):
    truth = PlanarModel(TRUE_H, -0.05, 0.0, WIDTH, HEIGHT)
    source, on_road = _scene_with_rooftops(destination, truth)
    source[155:295, 600:] = 110

    def register(**kwargs):
        reg = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'auto'}, **kwargs, **_matching())
        ends = np.array([[15, 225], [785, 225], [400, 15], [400, 435]], dtype=float)
        return np.linalg.norm(reg.model.apply(ends) - truth.apply(ends), axis=1), reg.road_note

    road, note = register(on_road=on_road)
    whole, _ = register()
    assert note.startswith('fitted to') and 'and to features beside the' in note
    assert road.mean() < whole.mean()


def test_mostly_plain_road_keeps_the_whole_frame_fit(destination):
    truth = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    source = _render_source(destination, truth)
    source[155:295, 240:] = 110

    def register(**kwargs):
        return estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'none'}, **kwargs, **_matching())

    kept, whole = register(on_road=_long_road), register()
    assert 'of the visible road has no inliers nearby' in kept.road_note
    np.testing.assert_allclose(kept.model.homography, whole.model.homography)


def test_whole_frame_fit_is_kept_when_it_explains_the_road_as_well(destination, monkeypatch):
    truth = PlanarModel(TRUE_H, -0.05, 0.0, WIDTH, HEIGHT)
    source, on_road = _scene_with_rooftops(destination, truth)

    def register():
        return estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'none'}, on_road=on_road,
                                     **_matching())

    assert register().road_note.startswith('fitted to')
    monkeypatch.setattr(registration, '_truncated_score', lambda *_: 1.0)
    kept = register()
    whole = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'none'}, **_matching())
    assert kept.road_note.startswith('whole-frame fit kept: it agrees')
    np.testing.assert_allclose(kept.model.homography, whole.model.homography)


@pytest.mark.parametrize('half_width, note', [(-1, 'only 0 inliers on the road'), (12, 'span only')])
def test_whole_frame_fit_is_kept_without_enough_road(destination, half_width, note):
    truth = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    source = _render_source(destination, truth)

    def narrow_road(points):
        return np.abs(project(np.linalg.inv(TRUE_H), points)[:, 1] - HEIGHT / 2) < half_width

    reg = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'auto'}, on_road=narrow_road,
                                **_matching())
    whole = estimate_registration(source, destination, logger, REFINEMENT, {'mode': 'auto'}, **_matching())
    assert note in reg.road_note and reg.road_note.startswith('whole-frame fit kept')
    np.testing.assert_allclose(reg.model.homography, whole.model.homography)


def test_score_counts_every_part_of_the_frame_the_same():
    rng = np.random.default_rng(6)
    model = PlanarModel(np.eye(3), 0.0, 0.0, WIDTH, HEIGHT)
    centre = rng.uniform([400, 200], [500, 260], size=(900, 2))
    corner = rng.uniform([0, 0], [100, 100], size=(10, 2))
    src = np.vstack((centre, corner))
    dst = src.copy()
    dst[-10:] += 50.0
    assert _truncated_score(model, src, dst, 3.0) > 1.0
    assert _truncated_score(model, src[:-10], dst[:-10], 3.0) == 0.0
    assert _truncated_score(model, corner[:1], corner[:1] + 1.0, 3.0) == pytest.approx(2.0)


ORTHO_PARAMS = (126.63, 37.4, 3.4e-7, -2.71e-7, 0.0, 0.0)


def _segmentation(x1=1000):
    """One 1000 x 100 px lane polygon (about 30 x 3 m)."""
    return pd.DataFrame({'Section': ['N1'], 'Lane': [1], 'tlx': [0], 'tly': [0], 'blx': [0], 'bly': [100],
                         'brx': [x1], 'bry': [100], 'trx': [x1], 'try': [0]})


def _georef(**refinement):
    config = load_config('default', logger)['georef']
    return {**config, 'refinement': {**config['refinement'], **refinement}}


def test_road_region_is_the_lane_polygons_widened_in_metres():
    points = np.array([[500.0, 50.0], [500.0, 130.0], [500.0, 160.0], [500.0, 190.0]])
    inside = get_road_region(_segmentation(), _georef(road_margin_m=2.0), ORTHO_PARAMS, 'A', logger).contains(points)
    assert inside.tolist() == [True, True, True, False]
    inside = get_road_region(_segmentation(), _georef(road_margin_m=0), ORTHO_PARAMS, 'A', logger).contains(points)
    assert inside.tolist() == [True, False, False, False]


def test_road_region_is_skipped_when_off_or_without_a_segmentation_file():
    assert get_road_region(pd.DataFrame(), _georef(), ORTHO_PARAMS, 'A', logger) is None
    assert get_road_region(_segmentation(), _georef(road_only=False), ORTHO_PARAMS, 'A', logger) is None
    assert get_road_region(_segmentation(), _georef(enabled=False), ORTHO_PARAMS, 'A', logger) is None


def test_a_wrong_crs_stops_before_any_registration():
    config = _georef()
    config['transformation'] = {**config['transformation'], 'target_crs': 'epsg:4326'}
    with pytest.raises(SystemExit):
        get_road_region(_segmentation(), config, ORTHO_PARAMS, 'A', logger)


@pytest.mark.parametrize('margin', [-1, 'wide', None, True, float('nan')])
def test_invalid_road_margin_is_rejected(margin):
    with pytest.raises(SystemExit):
        validate_refinement_config(_georef(road_margin_m=margin), logger)
    validate_refinement_config(_georef(road_margin_m=0), logger)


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


@pytest.mark.parametrize('scores, keeps_radial', [((2.0, 1.0), True), ((1.0, 2.0), False)])
def test_choice_of_the_radial_term_follows_the_given_scores(scores, keeps_radial):
    plain = PlanarModel(TRUE_H, 0.0, 0.0, WIDTH, HEIGHT)
    radial = PlanarModel(TRUE_H, -0.02, 0.0, WIDTH, HEIGHT)
    points = np.random.default_rng(4).uniform([0, 0], [WIDTH, HEIGHT], size=(200, 2))
    model, *_ = _choose_radial(plain, points, plain.apply(points), radial, points, radial.apply(points), 'auto',
                               {'min_improvement': 0.0}, 3.0, logger, points, scores)
    assert model is (radial if keeps_radial else plain)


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


def test_changed_segmentation_recomputes_the_cached_registration(tmp_path):
    (tmp_path / 'master_frames').mkdir()
    (tmp_path / 'A.png').write_bytes(b'not really a png')
    master = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    config = _georef()
    regions = [get_road_region(_segmentation(x1), config, ORTHO_PARAMS, 'A', logger) for x1 in (1000, 1000, 2000)]
    calls = []
    with patch.object(georeference, 'compute_registration', return_value=_registration()) as compute, \
            patch.object(georeference, 'get_orthophoto', return_value=np.zeros((10, 10, 3), np.uint8)):
        for road in [*regions, None]:
            get_master_to_ortho_registration(master, tmp_path, None, 'A', False, config, logger, road)
            calls.append(compute.call_count)
    assert calls == [1, 1, 2, 3]
    assert compute.call_args.kwargs['on_road'] is None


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
