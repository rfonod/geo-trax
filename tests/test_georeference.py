# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the pure coordinate-transform and kinematics helpers in georeference.py."""

import argparse
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from geotrax.georeference import (
    resolve_reference_frame,
    add_georeferencing_args,
    apply_filter,
    apply_homography,
    calculate_visibility,
    check_crs,
    compute_acceleration,
    compute_hash,
    compute_registration,
    compute_kinematics,
    compute_matching_hash,
    compute_speed,
    create_and_format_georeferenced_df,
    create_polygon,
    interpolate_missing_points,
    ortho2geo,
    ortho2local,
    read_geotiff_parameters,
    read_ortho_config_file,
)
from geotrax.utils import registration
from geotrax.utils.config_utils import load_config
from geotrax.utils.registration import estimate_homography

logger = logging.getLogger(__name__)


def _parse_georef(argv):
    parser = argparse.ArgumentParser()
    add_georeferencing_args(parser)
    return parser.parse_args(argv)


def test_geo_gpu_flags_default_to_none():
    args = _parse_georef([])
    assert args.geo_gpu is None
    assert args.geo_gpu_device_id is None


def test_geo_gpu_flags_parse():
    args = _parse_georef(['--geo-gpu', '--geo-gpu-device-id', '3'])
    assert args.geo_gpu is True
    assert args.geo_gpu_device_id == 3
    assert _parse_georef(['--no-geo-gpu']).geo_gpu is False


def test_gpu_flags_forwarded_to_stabilizer():
    """gpu / gpu_device_id must reach the stabilo Stabilizer constructor unchanged."""
    mock_stab = MagicMock()
    mock_stab.get_cur_trans_matrix.return_value = np.eye(3)
    mock_stab.get_cur_num_keypoints.return_value = (12, 10)
    mock_stab.get_cur_inliers_count.return_value = 8
    mock_stab.get_cur_num_matches.return_value = 20
    img = np.zeros((4, 4), dtype=np.uint8)
    with patch('geotrax.utils.registration.Stabilizer', return_value=mock_stab) as ctor:
        estimate_homography(img, img, logger, gpu=True, gpu_device_id=3)
    _, kwargs = ctor.call_args
    assert kwargs['gpu'] is True
    assert kwargs['gpu_device_id'] == 3


def _georef_config(**matching):
    """A cfg -> georef section with refinement off, so a mocked Stabilizer's estimate is used as is."""
    return {'matching': matching, 'refinement': {'enabled': False}, 'distortion': {'mode': 'none'}, 'coverage': {}}


def test_compute_registration_defaults_gpu_off():
    """The georef default path leaves GPU disabled (device 0)."""
    img = np.zeros((4, 4), dtype=np.uint8)
    with patch('geotrax.utils.registration.Stabilizer', return_value=_mock_stabilizer()) as ctor:
        compute_registration(img, img, ('reference', 'ortho'), 'X', _georef_config(), logger)
    _, kwargs = ctor.call_args
    assert kwargs['gpu'] is False
    assert kwargs['gpu_device_id'] == 0


def test_geo_detector_and_device_default_to_none():
    args = _parse_georef([])
    assert args.geo_detector is None
    assert args.geo_device is None


def test_geo_detector_and_device_parse():
    args = _parse_georef(['--geo-detector', 'keynet', '--geo-device', 'cuda'])
    assert args.geo_detector == 'keynet'
    assert args.geo_device == 'cuda'
    assert _parse_georef(['-gdet', 'orb', '-gdev', 'mps']).geo_detector == 'orb'


def test_geo_detector_rejects_unknown_value():
    with pytest.raises(SystemExit):
        _parse_georef(['--geo-detector', 'not-a-detector'])
    with pytest.raises(SystemExit):
        _parse_georef(['--geo-device', 'tpu'])


def _mock_stabilizer(homography=None):
    mock_stab = MagicMock()
    mock_stab.get_cur_trans_matrix.return_value = np.eye(3) if homography is None else homography
    mock_stab.get_cur_num_keypoints.return_value = (12, 10)
    mock_stab.get_cur_inliers_count.return_value = 60
    mock_stab.get_cur_num_matches.return_value = 80
    points = np.array([[0.5, 0.5], [3.5, 0.5], [3.5, 3.5], [0.5, 3.5]], dtype=np.float32)
    mock_stab.get_cur_matches.return_value = (points, points.copy(), np.ones(4, dtype=bool))
    mock_stab.get_ransac_reproj_threshold.return_value = 3.0
    return mock_stab


def test_compute_registration_forwards_arbitrary_matching_keys():
    """New stabilo keys must reach the Stabilizer without a signature change here."""
    img = np.zeros((4, 4), dtype=np.uint8)
    config = _georef_config(detector_name='keynet', device='cuda', downsample_ratio=0.25, loftr_weights='indoor')
    with patch('geotrax.utils.registration.Stabilizer', return_value=_mock_stabilizer()) as ctor:
        compute_registration(img, img, ('reference', 'ortho'), 'X', config, logger)
    _, kwargs = ctor.call_args
    assert kwargs['detector_name'] == 'keynet'
    assert kwargs['device'] == 'cuda'
    assert kwargs['downsample_ratio'] == 0.25
    assert kwargs['loftr_weights'] == 'indoor'


def test_known_stabilizer_kwargs_come_from_stabilo():
    """The accepted keys are stabilo's own, and cover geo-trax's defaults and the shipped matching block."""
    assert registration.KNOWN_STABILIZER_KWARGS == registration.Stabilizer.configurable_keys()
    shipped = load_config('default', logger)['georef']['matching']
    for keys in (registration.DEFAULT_STABILIZER_KWARGS, registration.FIXED_STABILIZER_KWARGS, shipped):
        assert set(keys) <= registration.KNOWN_STABILIZER_KWARGS


def test_estimate_homography_warns_only_about_keys_stabilo_does_not_know(caplog):
    """A valid stabilo key that georef.matching does not ship passes silently; a typo is flagged."""
    img = np.zeros((4, 4), dtype=np.uint8)
    with patch('geotrax.utils.registration.Stabilizer', return_value=_mock_stabilizer()):
        with caplog.at_level(logging.WARNING):
            estimate_homography(img, img, logger, akaze_threshold=0.001, mask_margin_ratio=0.1)
        assert 'Unrecognized registration key' not in caplog.text
        with caplog.at_level(logging.WARNING):
            estimate_homography(img, img, logger, max_feature=1000)
    assert "Unrecognized registration key(s) ['max_feature']" in caplog.text


def test_estimate_homography_pins_registration_geometry():
    """Geometry keys are fixed by geo-trax and override whatever the config supplies."""
    img = np.zeros((4, 4), dtype=np.uint8)
    with patch('geotrax.utils.registration.Stabilizer', return_value=_mock_stabilizer()) as ctor:
        estimate_homography(img, img, logger, transformation_type='affine', mask_use=True)
    _, kwargs = ctor.call_args
    assert kwargs['transformation_type'] == 'projective'
    assert kwargs['mask_use'] is False
    assert kwargs['ref_multiplier'] == 1.0
    assert kwargs['match_query_frame'] == 'current'


def test_estimate_homography_caps_dl_max_features():
    """The RootSIFT-sized default would exhaust memory as a learned detector's top_k."""
    img = np.zeros((4, 4), dtype=np.uint8)
    with patch('geotrax.utils.registration.Stabilizer', return_value=_mock_stabilizer()) as ctor:
        estimate_homography(img, img, logger, detector_name='xfeat', max_features=250000)
    _, kwargs = ctor.call_args
    assert kwargs['max_features'] == registration.DL_MAX_FEATURES_CAP


def test_estimate_homography_attempts_once_below_retry_floor():
    """Regression: a max_features at/below the retry floor used to make ZERO attempts and fail."""
    img = np.zeros((4, 4), dtype=np.uint8)
    with patch('geotrax.utils.registration.Stabilizer', return_value=_mock_stabilizer()) as ctor:
        homography, _, _, _ = estimate_homography(img, img, logger, max_features=5000)
    assert ctor.call_count == 1
    assert homography is not None


def test_estimate_homography_retry_ladder_unchanged():
    """The shipped 250000 default must halve down exactly as it did before the refactor."""
    img = np.zeros((4, 4), dtype=np.uint8)
    failing = _mock_stabilizer()
    failing.get_cur_trans_matrix.return_value = None
    with patch('geotrax.utils.registration.Stabilizer', return_value=failing) as ctor:
        estimate_homography(img, img, logger)
    assert [c.kwargs['max_features'] for c in ctor.call_args_list] == [250000, 125000, 62500, 31250, 15625]


def test_estimate_homography_does_not_retry_loftr():
    """loftr is detector-free, so halving max_features cannot change the outcome."""
    img = np.zeros((4, 4), dtype=np.uint8)
    failing = _mock_stabilizer()
    failing.get_cur_trans_matrix.return_value = None
    with patch('geotrax.utils.registration.Stabilizer', return_value=failing) as ctor:
        estimate_homography(img, img, logger, detector_name='loftr')
    assert ctor.call_count == 1


def test_apply_homography_identity():
    x = np.array([0.0, 1.0, 5.0])
    y = np.array([0.0, 2.0, 5.0])
    out_x, out_y = apply_homography(x, y, np.eye(3))
    np.testing.assert_allclose(out_x, x)
    np.testing.assert_allclose(out_y, y)


def test_apply_homography_translation():
    homography = np.array([[1, 0, 5], [0, 1, 3], [0, 0, 1]], dtype=float)
    out_x, out_y = apply_homography(np.array([0.0, 1.0]), np.array([0.0, 1.0]), homography)
    np.testing.assert_allclose(out_x, [5.0, 6.0])
    np.testing.assert_allclose(out_y, [3.0, 4.0])


def test_ortho2geo_affine():
    # params: (lng0, lat0, dlng, dlat, skew_x, skew_y)
    params = (100.0, 50.0, 2.0, 3.0, 0.0, 0.0)
    lat, lng = ortho2geo(np.array([1.0, 2.0]), np.array([4.0, 5.0]), params)
    np.testing.assert_allclose(lng, [102.0, 104.0])
    np.testing.assert_allclose(lat, [62.0, 65.0])


def test_ortho2local_reprojects_to_utm():
    # Exercises the real geographic->projected reprojection (not an identity CRS).
    # With identity params, ortho_x->longitude and ortho_y->latitude; reprojecting
    # (lon=6.6, lat=46.5) into UTM 31N (EPSG:32631) yields a known easting/northing.
    params = (0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    x_local, y_local = ortho2local(
        np.array([6.6]), np.array([46.5]), params, 'EPSG:4326', 'EPSG:32631'
    )
    np.testing.assert_allclose(x_local, [776225.4478], atol=1e-2)
    np.testing.assert_allclose(y_local, [5155902.1301], atol=1e-2)


def test_compute_speed():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])
    np.testing.assert_allclose(compute_speed(x, y, fps=1.0), [1.0, 1.0])
    np.testing.assert_allclose(compute_speed(x, y, fps=2.0), [2.0, 2.0])


def test_compute_acceleration():
    speed = np.array([1.0, 2.0, 4.0])
    np.testing.assert_allclose(compute_acceleration(speed, fps=1.0), [1.0, 2.0])


def test_apply_filter_gaussian_preserves_constant():
    data = np.full(10, 3.0)
    np.testing.assert_allclose(apply_filter(data, kernel_size=2, filter_type='gaussian'), 3.0)


def test_apply_filter_savgol_preserves_linear_interior():
    # A quadratic-order Savitzky-Golay filter reproduces linear data exactly in the
    # interior; only the edges differ due to 'nearest' boundary handling.
    data = np.arange(10.0)
    filtered = apply_filter(data, kernel_size=5, filter_type='savgol')
    np.testing.assert_allclose(filtered[2:-2], data[2:-2], atol=1e-9)


def test_apply_filter_savgol_forces_odd_window():
    # Even kernel sizes are bumped to the next odd window without error.
    out = apply_filter(np.arange(8.0), kernel_size=4, filter_type='savgol')
    assert out.shape == (8,)


def test_apply_filter_invalid_type_raises():
    with pytest.raises(ValueError):
        apply_filter(np.zeros(5), kernel_size=3, filter_type='nope')


def test_interpolate_missing_points_no_gaps():
    frames = np.array([0, 1, 2])
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])
    xi, yi, present = interpolate_missing_points(frames, x, y)
    np.testing.assert_allclose(xi, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(present, [0, 1, 2])


def test_interpolate_missing_points_fills_gap():
    frames = np.array([0, 2])
    x = np.array([0.0, 2.0])
    y = np.array([0.0, 4.0])
    xi, yi, present = interpolate_missing_points(frames, x, y)
    # One synthetic midpoint inserted at frame 1.
    np.testing.assert_allclose(xi, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(yi, [0.0, 2.0, 4.0])
    np.testing.assert_array_equal(present, [0, 2])  # original (present) samples


def test_calculate_visibility_margins():
    track_ids = np.array([1, 2])
    # frame_size is (height, width)
    bbox = np.array([[50.0, 50.0, 10.0, 10.0],   # well inside -> visible
                     [2.0, 2.0, 10.0, 10.0]])     # straddles the edge -> not visible
    visibility = calculate_visibility(track_ids, bbox, frame_size=(100, 100), visibility_margin=4)
    np.testing.assert_array_equal(visibility, [True, False])


# --- read_ortho_config_file --------------------------------------------------

def test_read_ortho_config_file_parses_values(tmp_path):
    content = '# origin params\n10.5 20.3\n15.0 25.1\n'
    filepath = tmp_path / 'A.txt'
    filepath.write_text(content)
    result = read_ortho_config_file(filepath)
    np.testing.assert_allclose(result, [[10.5, 20.3], [15.0, 25.1]])


def test_read_ortho_config_file_skips_blank_lines(tmp_path):
    content = '1.0 2.0\n\n3.0 4.0\n'
    filepath = tmp_path / 'B.txt'
    filepath.write_text(content)
    result = read_ortho_config_file(filepath)
    assert result.shape == (2, 2)


# --- create_polygon ----------------------------------------------------------

def test_create_polygon_area():
    row = pd.Series({
        'tlx': 0, 'tly': 0,
        'blx': 0, 'bly': 100,
        'brx': 100, 'bry': 100,
        'trx': 100, 'try': 0,
    })
    poly = create_polygon(row)
    assert poly.is_valid
    assert poly.area == pytest.approx(10000.0)


# --- compute_hash ------------------------------------------------------------

def test_compute_hash_is_deterministic():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    assert compute_hash(img) == compute_hash(img)


def test_compute_hash_differs_for_different_images():
    img_a = np.zeros((10, 10, 3), dtype=np.uint8)
    img_b = np.ones((10, 10, 3), dtype=np.uint8)
    assert compute_hash(img_a) != compute_hash(img_b)


def test_compute_hash_is_md5_hex():
    img = np.zeros((4, 4), dtype=np.uint8)
    h = compute_hash(img)
    assert isinstance(h, str) and len(h) == 32


# --- compute_kinematics ------------------------------------------------------

def test_compute_kinematics_single_track_constant_speed():
    # Vehicle moves 1 m/frame on the x-axis for 5 consecutive frames.
    track_ids = np.array([1, 1, 1, 1, 1])
    frame_num = np.array([0, 1, 2, 3, 4])
    x_local = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y_local = np.zeros(5)
    visibility = np.ones(5, dtype=bool)
    speed, acc = compute_kinematics(
        track_ids, frame_num, x_local, y_local, visibility,
        fps=1.0, filter_type='gaussian', kernel_size=1,
    )
    assert np.isnan(speed[0])
    np.testing.assert_allclose(speed[1:], 3.6, rtol=1e-4)  # 1 m/s * 3.6 = 3.6 km/h
    assert np.isnan(acc[0]) and np.isnan(acc[1])
    np.testing.assert_allclose(acc[2:], 0.0, atol=1e-6)


def test_compute_kinematics_insufficient_visible_points_returns_nan():
    # Only 2 visible detections → threshold of 3 not met → all NaN.
    track_ids = np.array([2, 2])
    frame_num = np.array([0, 1])
    x_local = np.array([0.0, 1.0])
    y_local = np.zeros(2)
    visibility = np.ones(2, dtype=bool)
    speed, acc = compute_kinematics(
        track_ids, frame_num, x_local, y_local, visibility,
        fps=1.0, filter_type='gaussian', kernel_size=1,
    )
    assert np.all(np.isnan(speed))
    assert np.all(np.isnan(acc))


def test_compute_kinematics_interpolated_rows_excluded():
    # Real frames at indices 0, 2, 4, 6, 8 (every other); odd indices are synthetic.
    # Kinematics must be NaN for interpolated rows and correct for real ones.
    track_ids = np.ones(9, dtype=int)
    frame_num = np.arange(9)
    x_local = np.arange(9, dtype=float)
    y_local = np.zeros(9)
    visibility = np.ones(9, dtype=bool)
    is_interp = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0])

    speed, acc = compute_kinematics(
        track_ids, frame_num, x_local, y_local, visibility,
        fps=1.0, filter_type='gaussian', kernel_size=1,
        is_interpolated=is_interp,
    )
    # Interpolated rows must remain NaN
    assert np.all(np.isnan(speed[[1, 3, 5, 7]]))
    assert np.all(np.isnan(acc[[1, 3, 5, 7]]))
    # First real frame always NaN; remaining real frames have computed speed
    assert np.isnan(speed[0])
    np.testing.assert_allclose(speed[[2, 4, 6, 8]], 3.6, rtol=1e-4)


# --- create_and_format_georeferenced_df --------------------------------------

def _make_georef_inputs(n_veh=3, n_frames=4):
    total = n_veh * n_frames
    return dict(
        track_id=np.repeat(np.arange(1, n_veh + 1), n_frames),
        timestamps=np.array([]),
        frame_num=np.tile(np.arange(n_frames), n_veh),
        x_stab_ortho=np.full(total, 123.456),
        y_stab_ortho=np.full(total, 234.567),
        x_local=np.full(total, 1000.123),
        y_local=np.full(total, 2000.456),
        latitude=np.full(total, 37.123456789),
        longitude=np.full(total, 127.987654321),
        veh_dim_real=(np.full(total, 4.567), np.full(total, 1.876)),
        class_id=np.zeros(total, dtype=int),
        v_speed=np.full(total, 50.0),
        v_acceleration=np.zeros(total),
        road_section=None,
        lane_number=None,
        visibility=np.ones(total, dtype=bool),
    )


def test_create_and_format_georeferenced_df_columns_and_length():
    inputs = _make_georef_inputs()
    df = create_and_format_georeferenced_df(**inputs, min_traj_length=0, logger=logger)
    assert len(df) == 12
    assert 'Timestamp' not in df.columns
    assert 'Road_Section' not in df.columns
    assert 'Lane_Number' not in df.columns
    assert 'Vehicle_ID' in df.columns and 'Visibility' in df.columns


def test_create_and_format_georeferenced_df_rounding():
    inputs = _make_georef_inputs(n_veh=1, n_frames=1)
    df = create_and_format_georeferenced_df(**inputs, min_traj_length=0, logger=logger)
    assert df['Ortho_X'].iloc[0] == pytest.approx(round(123.456, 1))
    assert df['Local_X'].iloc[0] == pytest.approx(round(1000.123, 2))
    assert df['Longitude'].iloc[0] == pytest.approx(round(127.987654321, 7), abs=1e-12)
    assert df['Latitude'].iloc[0] == pytest.approx(round(37.123456789, 7), abs=1e-12)


def test_create_and_format_georeferenced_df_visibility_is_int():
    inputs = _make_georef_inputs(n_veh=1, n_frames=1)
    df = create_and_format_georeferenced_df(**inputs, min_traj_length=0, logger=logger)
    assert df['Visibility'].dtype.kind == 'i'


def test_create_and_format_georeferenced_df_min_traj_length_filters():
    # 4 rows per vehicle but min_traj_length=5 → all three vehicles removed.
    inputs = _make_georef_inputs(n_veh=3, n_frames=4)
    df = create_and_format_georeferenced_df(**inputs, min_traj_length=5, logger=logger)
    assert len(df) == 0


def _anchor_setup(tmp_path, recorded, configured, ref_frame=0, cli_provided=()):
    source = tmp_path / 'A1.mp4'
    if recorded is not None:
        (tmp_path / 'results').mkdir()
        (tmp_path / 'results' / 'A1.yaml').write_text(f'processing:\n  cut_frame_left: {recorded}\n')
    args = argparse.Namespace(source=source, ref_frame=ref_frame, _cli_provided=frozenset(cli_provided))
    full_config = {'main': {'processing': {'cut_frame_left': configured}, 'output': {'folder': 'results'}}}
    return args, full_config


def test_resolve_reference_frame_prefers_the_recorded_stabilization_anchor(tmp_path):
    """A separate georeference run without --cut-frame-left must still use extract's anchor."""
    args, full_config = _anchor_setup(tmp_path, recorded=300, configured=0)
    config = {}
    resolve_reference_frame(args, full_config, config, logger)
    assert args.ref_frame == 300
    assert config['processing']['ref_frame'] == 300


def test_resolve_reference_frame_falls_back_to_this_runs_cut_frame_left(tmp_path):
    args, full_config = _anchor_setup(tmp_path, recorded=None, configured=40)
    resolve_reference_frame(args, full_config, {}, logger)
    assert args.ref_frame == 40


def test_resolve_reference_frame_keeps_an_explicit_ref_frame(tmp_path):
    args, full_config = _anchor_setup(tmp_path, recorded=300, configured=0, ref_frame=5, cli_provided={'ref_frame'})
    resolve_reference_frame(args, full_config, {}, logger)
    assert args.ref_frame == 5


# --- compute_matching_hash ---------------------------------------------------

_MATCHING = {'detector_name': 'rsift', 'downsample_ratio': 1.0, 'gpu': False, 'gpu_device_id': 0, 'device': 'auto'}


def test_matching_hash_ignores_where_the_registration_runs():
    """Switching GPU/device must not invalidate the shared master -> orthophoto cache."""
    moved = {**_MATCHING, 'gpu': True, 'gpu_device_id': 1, 'device': 'cuda'}
    assert compute_matching_hash(moved) == compute_matching_hash(_MATCHING)


def test_matching_hash_of_the_default_block_is_unchanged():
    """Caches written before placement keys were normalized must keep their hash."""
    from geotrax.georeference import compute_config_hash
    assert compute_matching_hash(_MATCHING) == compute_config_hash(_MATCHING)


def test_matching_hash_still_tracks_what_is_computed():
    assert compute_matching_hash({**_MATCHING, 'detector_name': 'orb'}) != compute_matching_hash(_MATCHING)


# --- read_geotiff_parameters -------------------------------------------------

def test_geotiff_transformation_matrix_alone_gives_origin_scale_and_skew():
    """A compliant skewed GeoTIFF carries 34264 without the tiepoint/scale tags."""
    matrix = (0.1, 0.01, 0.0, 127.0, 0.02, -0.1, 0.0, 37.0, 0, 0, 0, 0, 0, 0, 0, 1)
    tif = SimpleNamespace(tag_v2={34264: matrix})
    assert read_geotiff_parameters(tif) == (127.0, 37.0, 0.1, -0.1, 0.01, 0.02)


def test_geotiff_tiepoint_and_scale_give_an_unskewed_transform():
    tif = SimpleNamespace(tag_v2={33922: (0, 0, 0, 127.0, 37.0, 0), 33550: (0.1, 0.1, 0)})
    assert read_geotiff_parameters(tif) == (127.0, 37.0, 0.1, -0.1, 0.0, 0.0)


def test_geotiff_without_georeferencing_tags_returns_none():
    assert read_geotiff_parameters(SimpleNamespace(tag_v2={33922: (0, 0, 0, 1, 2, 0)})) is None


# --- check_crs ---------------------------------------------------------------

SONGDO, VIENNA = (37.389, 126.663), (48.21, 16.37)


@pytest.fixture
def fresh_crs_warnings(monkeypatch):
    """check_crs warns once per CRS and location per process; give every test a clean slate."""
    monkeypatch.setattr('geotrax.georeference._crs_warnings_issued', set())


def _check(site, source='epsg:4326', target='epsg:5186', location='A'):
    lat, lon = site
    check_crs(np.array([lat, lat + 1e-4, np.nan]), np.array([lon, lon + 1e-4, np.nan]), source, target, location, logger)


def test_check_crs_accepts_the_korean_default_in_songdo(fresh_crs_warnings, caplog):
    _check(SONGDO)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_check_crs_warns_once_about_the_korean_default_elsewhere(fresh_crs_warnings, caplog):
    """EPSG:5186 stretches distances by about 28% in Vienna; the warning names the UTM zone to use."""
    _check(VIENNA)
    _check(VIENNA)
    warnings_ = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_) == 1
    assert 'stretches distances by 27.9%' in warnings_[0] and '--set target_crs=epsg:32633' in warnings_[0]


def test_check_crs_warns_again_for_another_location(fresh_crs_warnings, caplog):
    _check(VIENNA, location='A')
    _check(VIENNA, location='B')
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


@pytest.mark.parametrize('site, target', [(VIENNA, 'epsg:32633'), (SONGDO, 'epsg:32652')])
def test_check_crs_accepts_the_local_utm_zone(fresh_crs_warnings, caplog, site, target):
    _check(site, target=target)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_check_crs_catches_a_worldwide_crs_that_distorts_the_site(fresh_crs_warnings, caplog):
    """Web Mercator is valid everywhere, so only its scale factor (about 1.26 in Songdo) reveals the problem."""
    _check(SONGDO, target='epsg:3857')
    assert any('stretches distances by 25.9%' in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize('target', ['epsg:4326', 'epsg:2263', 'not-a-crs'])
def test_check_crs_stops_on_a_target_crs_that_is_not_projected_in_metres(fresh_crs_warnings, target):
    """Geographic degrees, US survey feet and an invalid CRS would all make the speeds meaningless."""
    with pytest.raises(SystemExit):
        _check(SONGDO, target=target)


def test_check_crs_stops_when_wgs84_parameters_are_not_degrees(fresh_crs_warnings):
    """A UTM GeoTIFF read as WGS 84 gives eastings and northings in the Latitude/Longitude columns."""
    with pytest.raises(SystemExit):
        _check((4140000.0, 300000.0))


def test_check_crs_warns_that_a_projected_source_crs_fills_latitude_with_northings(fresh_crs_warnings, caplog):
    _check((4140000.0, 300000.0), source='epsg:32652', target='epsg:32652')
    assert any('Latitude/Longitude columns will hold its coordinates' in r.getMessage() for r in caplog.records)
