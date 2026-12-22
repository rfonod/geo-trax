#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Authors: Robert Fonod (robert.fonod@ieee.org)

"""
registration.py - Image registration via Stabilo.

Estimates a homography between two images by delegating feature detection, matching and
robust model fitting to a `stabilo` Stabilizer. Every stabilo parameter is configurable:
keyword arguments are forwarded verbatim on top of DEFAULT_STABILIZER_KWARGS, so new
stabilo options (such as the learning-based detectors and their `device`) need adding only
to the config, mirroring how the extraction stage does `Stabilizer(**config['stabilo'])`.
Only the registration geometry in FIXED_STABILIZER_KWARGS is pinned. This is the single
implementation shared by the georeferencing stage and the analysis tools.

estimate_registration() adds an optional refinement on top of stabilo's MAGSAC++ estimate: guided
matching over the whole frame, a robust refit of the homography, optionally together with a radial
lens-distortion term of the source camera (PlanarModel) and optionally to the features on the road
alone, and the inliers needed for a coverage check (inlier_coverage).
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from stabilo import Stabilizer

DEFAULT_STABILIZER_KWARGS = {
    'detector_name': 'rsift',
    'matcher_name': 'bf',
    'filter_type': 'ratio',
    'sift_enable_precise_upscale': True,
    'rsift_eps': 1e-8,
    'max_features': 250000,
    'filter_ratio': 0.55,
    'ransac_method': cv2.USAC_MAGSAC,
    'ransac_epipolar_threshold': 3.0,
    'ransac_threshold_space': 'full',
    'ransac_max_iter': 10000,
    'ransac_confidence': 0.999999,
    'clahe': False,
    'downsample_ratio': 1.0,
    'gpu': False,
    'gpu_device_id': 0,
}
"""Registration defaults: RootSIFT, brute-force matching with a ratio test, and MAGSAC++.

The single source of truth for registration, and the fallback for any key absent from
`georef.matching`. Every key can be overridden from the config, the CLI or the keyword arguments
of [`estimate_homography`][geotrax.utils.registration.estimate_homography].
"""

FIXED_STABILIZER_KWARGS = {
    'transformation_type': 'projective',
    'mask_use': False,
    'ref_multiplier': 1.0,
    'match_query_frame': 'current',
}
"""Registration geometry pinned regardless of the config.

Callers assume a full-resolution 3x3 source-to-destination homography estimated from a single
image pair with no exclusion mask, so a supplied value for any of these keys is ignored with a
warning.
"""

MIN_MAX_FEATURES = 10000
"""Lowest `max_features` that the halving retry in `estimate_homography` goes down to."""

DL_MAX_FEATURES_CAP = 8192
"""Ceiling on `max_features` for the learning-based detectors, which consume it as `top_k`."""

DETECTOR_CHOICES = list(Stabilizer.VALID_DETECTORS)
"""Every detector name stabilo accepts; the `choices` of `--stab-detector` and `--geo-detector`."""

DEVICE_CHOICES = list(Stabilizer.VALID_DEVICES)
"""Every torch device name stabilo accepts; the `choices` of `--stab-device` and `--geo-device`."""

DL_DETECTORS = set(Stabilizer.DL_DETECTORS)
"""The learning-based (kornia) detectors, which run on a torch device instead of OpenCV."""

KNOWN_STABILIZER_KWARGS = Stabilizer.configurable_keys()
"""Every key `estimate_homography` forwards to the Stabilizer without a warning.

Taken from stabilo's `Stabilizer.configurable_keys()`, the keys of its own default config, so it
covers every option the installed stabilo accepts, including those `georef.matching` does not ship
(e.g. `akaze_threshold`), and needs no update when stabilo gains one.
"""


def _clamp_dl_max_features(kwargs: dict, logger: logging.Logger) -> None:
    """Cap max_features for the learning-based detectors, which consume it as top_k / num_features."""
    if kwargs['detector_name'] in DL_DETECTORS and kwargs['max_features'] > DL_MAX_FEATURES_CAP:
        logger.warning(
            f"detector_name='{kwargs['detector_name']}' is a learning-based detector; capping max_features "
            f"{kwargs['max_features']} -> {DL_MAX_FEATURES_CAP}. The registration default is sized for RootSIFT "
            f"and would exhaust memory here. Set cfg -> georef -> matching -> max_features <= "
            f"{DL_MAX_FEATURES_CAP} to silence this."
        )
        kwargs['max_features'] = DL_MAX_FEATURES_CAP


def estimate_homography(img_src: np.ndarray, img_dst: np.ndarray, logger: logging.Logger,
                        **stabilizer_kwargs: Any) -> tuple:
    """Estimate the homography that maps source image coordinates to destination coordinates.

    The destination is the Stabilizer's reference frame and the source its current frame, so the
    RANSAC reprojection threshold is evaluated in destination coordinates. If detection or matching
    fails, `max_features` is halved and the registration retried, down to
    [`MIN_MAX_FEATURES`][geotrax.utils.registration.MIN_MAX_FEATURES]; the detector-free `loftr`
    ignores `max_features` and is not retried.

    Args:
        img_src: Source image, e.g. a video frame.
        img_dst: Destination image, e.g. an orthophoto.
        logger: Receives the warnings about ignored keys, capped feature counts and retries.
        **stabilizer_kwargs: Any [`Stabilizer`](https://rfonod.github.io/stabilo/) parameter,
            typically the whole `georef.matching` block. Applied on top of
            [`DEFAULT_STABILIZER_KWARGS`][geotrax.utils.registration.DEFAULT_STABILIZER_KWARGS].
            A key outside
            [`KNOWN_STABILIZER_KWARGS`][geotrax.utils.registration.KNOWN_STABILIZER_KWARGS] is
            most likely a typo: it is passed on with a warning, and stabilo ignores it. The keys in
            [`FIXED_STABILIZER_KWARGS`][geotrax.utils.registration.FIXED_STABILIZER_KWARGS] are
            pinned, and `max_features` is capped at
            [`DL_MAX_FEATURES_CAP`][geotrax.utils.registration.DL_MAX_FEATURES_CAP] for the
            learning-based detectors.

    Returns:
        `(H, inliers_count, num_matches, (n_src_kpts, n_dst_kpts))` on success, where `H` is the 3x3
            homography, `inliers_count` the number of RANSAC inliers and `num_matches` the number of
            filtered matches passed to the robust fit. `(None, None, None, None)` when every
            attempt failed.

    Raises:
        ValueError: From stabilo, for an invalid parameter combination. In particular `gpu=True`
            needs `detector_name='orb'` and a CUDA-enabled OpenCV build, and has no CPU fallback;
            the learning-based detectors use `device='cuda'` instead.
        RuntimeError: From a learning-based detector that runs out of memory (also `MemoryError`);
            stabilo re-raises it instead of reporting a failed registration. Lower `downsample_ratio`
            or `max_features`, or switch `device`.

    Examples:
        Register a drone frame to an orthophoto with the shipped matching settings:

        ```python
        import cv2
        from geotrax.utils.config_utils import load_config
        from geotrax.utils.logging_utils import setup_logger
        from geotrax.utils.registration import estimate_homography

        logger = setup_logger("register", dry_run=True)
        matching = load_config("default", logger)["georef"]["matching"]
        frame, ortho = cv2.imread("frame.png"), cv2.imread("ortho.png")
        H, inliers, matches, _ = estimate_homography(frame, ortho, logger, **matching)
        ```
    """
    stabilizer = _run_stabilizer(img_src, img_dst, logger, stabilizer_kwargs)
    if stabilizer is None:
        return None, None, None, None
    n_dst_kpts, n_src_kpts = stabilizer.get_cur_num_keypoints()  # (ref=dst, cur=src)
    return (stabilizer.get_cur_trans_matrix(), stabilizer.get_cur_inliers_count(),
            stabilizer.get_cur_num_matches(), (n_src_kpts, n_dst_kpts))


def _run_stabilizer(img_src: np.ndarray, img_dst: np.ndarray, logger: logging.Logger,
                    stabilizer_kwargs: dict) -> Stabilizer | None:
    """Register img_src onto img_dst with a Stabilizer, halving max_features on failure.

    Returns the Stabilizer that produced a homography, so callers can read its matches and
    features, or None when every attempt failed (logged as an error).
    """
    unknown = sorted(set(stabilizer_kwargs) - KNOWN_STABILIZER_KWARGS)
    if unknown:
        logger.warning(f"Unrecognized registration key(s) {unknown}, which stabilo ignores; check cfg -> georef -> "
                       f"matching for typos.")

    kwargs = {**DEFAULT_STABILIZER_KWARGS, **stabilizer_kwargs}

    clashes = sorted(
        k for k, v in FIXED_STABILIZER_KWARGS.items() if k in stabilizer_kwargs and stabilizer_kwargs[k] != v
    )
    if clashes:
        pinned = {k: FIXED_STABILIZER_KWARGS[k] for k in clashes}
        logger.warning(f"Ignoring registration-fixed key(s) {clashes}; they are pinned to {pinned}.")
    kwargs.update(FIXED_STABILIZER_KWARGS)

    _clamp_dl_max_features(kwargs, logger)
    detector_name = kwargs['detector_name']
    max_features_to_try = kwargs.pop('max_features')

    while True:
        stabilizer = Stabilizer(max_features=max_features_to_try, **kwargs)
        stabilizer.set_ref_frame(img_dst)
        stabilizer.stabilize(img_src)
        if stabilizer.get_cur_trans_matrix() is not None:
            return stabilizer

        next_try = max_features_to_try // 2
        if detector_name == 'loftr' or next_try < MIN_MAX_FEATURES:
            break
        logger.warning(
            f"Feature detection or matching failed with {max_features_to_try} max_features. "
            f"Trying with {next_try} max_features."
        )
        max_features_to_try = next_try

    logger.error("Feature detection failed with all attempted feature counts.")
    return None


DISTORTION_MODES = ('none', 'estimate', 'auto')
"""Accepted values of `georef.distortion.mode`: no radial term, always estimate it, or keep it only where it helps."""

MAX_RADIAL_SHIFT = 0.1
"""Largest radial shift at the frame corner, as a fraction of half the frame width, accepted as lens distortion.

A larger fitted shift is not a plausible lens model but a fit that went astray, so the radial term
is dropped with a warning in either distortion mode.
"""

GUIDED_CANDIDATES = 64
"""Destination keypoints nearest to a predicted position that guided matching compares descriptors with."""

GUIDED_CHUNK = 2048
"""Source keypoints matched per block in guided matching, which bounds its memory."""

DEFAULT_SEARCH_RADII_PCT = (1.2, 0.5, 0.25)
"""Guided-matching search radii in percent of the source frame's width, used when the config gives none.

Relative to the width rather than in pixels because what the first radius must cover, the error of
the starting homography (lens distortion, parallax), grows with the resolution at a given camera and
altitude. On a 3840-px (4K) frame they are 46, 19 and 10 px. Tested at Songdo with keypoints rescaled
to half and double resolution: the road errors matched those of fixed pixel radii within noise.
"""

REFITS_PER_RADIUS = 2
"""Refits per search radius in the refinement, each on the matches the previous model fits.

The first radius refits on all guided matches, so that the parts of the frame the starting model
got wrong can pull it; later radii keep only the matches within the inlier threshold. That strict
cut lets the fit lock onto the dominant plane, the ground, as MAGSAC++ does: rooftops near the
frame edges are displaced outwards by parallax, which mimics the opposite of barrel distortion,
so a looser cut averages the two and hides the lens distortion (seen at Songdo location E).
"""


SCORE_GRID = 6
"""Grid cells along the frame's width over which the score deciding on the radial term is averaged."""

SCORE_CELL_MATCHES = 3
"""Matches a grid cell needs to count in that score."""

MIN_ROAD_INLIERS = 50
"""Inliers on the road needed to accept the fit to the road; with fewer, the whole-frame fit is kept."""

MIN_ROAD_HULL_SHARE = 0.1
"""Share of the source frame that the inliers on the road must span (convex hull).

A single straight road, or one that only crosses a corner of the frame, does not pin down a
homography, so the whole-frame fit is kept.
"""

ROAD_REACH = 0.1
"""How far an inlier on the road pins down the road around it, as a share of the frame's width.

Where the visible road has no inlier within this distance (plain asphalt, or features the orthophoto
does not show), the features beside that stretch, up to the same distance from it, join the fit to
the road.
"""

MAX_BARE_ROAD_SHARE = 0.2
"""Share of the visible road that may lie beyond ROAD_REACH of every inlier on the road; above it, the
whole-frame fit is kept.

What matters for the fit to the road is less the number of features than how they are spread. In
tests at the 20 Songdo locations with road features removed at random or from parts of the frame, a
fit to the remaining ones alone was worse than the whole-frame fit in the outer part of the frame by
over 5 cm in about half of the cases, at worst by metres. With the checks here, that happened in 1 of
120 cases, by 7 cm. With all features, at most 7% of the visible road was bare.
"""

ROAD_SAMPLES = 96
"""Positions along the frame's width at which the visible road is checked for inliers nearby."""

MAX_ROAD_REFITS = 3
"""Most rounds of refitting the radial model to the road; each starts from the one before, while that helps.

Where the whole-frame fit misses the lens distortion, one round does not get all the way: each finds
correct matches farther out than the last.
"""


def undistort_points(points: np.ndarray, k1: float, k2: float, width: int, height: int) -> np.ndarray:
    """Remove radial lens distortion from pixel positions.

    The model is `q_u = q (1 + k1 r^2 + k2 r^4)`, where `q` is the position relative to the frame
    centre in units of half the frame width and `r = |q|`. A negative `k1` is barrel distortion.
    The result is again in pixels of the same frame, so with `k1 = k2 = 0` points are unchanged.

    Args:
        points: Pixel positions, shape (N, 2).
        k1: Second-order radial coefficient.
        k2: Fourth-order radial coefficient.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        The undistorted positions, shape (N, 2), as float64.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if k1 == 0.0 and k2 == 0.0:
        return points.copy()
    centre = np.array([width / 2, height / 2])
    half_width = width / 2
    q = (points - centre) / half_width
    r2 = (q ** 2).sum(axis=1, keepdims=True)
    return centre + half_width * q * (1 + k1 * r2 + k2 * r2 ** 2)


def project(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map pixel positions through a 3x3 homography.

    Args:
        homography: The 3x3 matrix.
        points: Positions, shape (N, 2).

    Returns:
        The mapped positions, shape (N, 2), as float64.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mapped = np.c_[points, np.ones(len(points))] @ np.asarray(homography, dtype=np.float64).T
    return mapped[:, :2] / mapped[:, 2:3]


@dataclass(frozen=True)
class PlanarModel:
    """A map from source-frame pixels to destination pixels: radial undistortion, then a homography.

    With `k1 = k2 = 0` it is the plain homography geo-trax has always used. The homography acts on
    undistorted source pixels (see
    [`undistort_points`][geotrax.utils.registration.undistort_points]).

    Attributes:
        homography: 3x3 matrix from undistorted source pixels to destination pixels.
        k1: Second-order radial coefficient of the source camera.
        k2: Fourth-order radial coefficient of the source camera.
        width: Source frame width in pixels (sets the distortion centre and scale).
        height: Source frame height in pixels.
    """

    homography: np.ndarray
    k1: float = 0.0
    k2: float = 0.0
    width: int = 0
    height: int = 0

    @property
    def has_distortion(self) -> bool:
        """Whether the model carries a non-zero radial term."""
        return self.k1 != 0.0 or self.k2 != 0.0

    def undistort(self, points: np.ndarray) -> np.ndarray:
        """Remove this model's radial distortion from source pixel positions."""
        return undistort_points(points, self.k1, self.k2, self.width, self.height)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Map source pixel positions, shape (N, 2), to destination pixels."""
        return project(self.homography, self.undistort(points))

    def then(self, homography: np.ndarray) -> 'PlanarModel':
        """Return this model followed by a further homography on the destination side."""
        composed = np.asarray(homography, dtype=np.float64) @ self.homography
        return PlanarModel(composed / composed[2, 2], self.k1, self.k2, self.width, self.height)

    def corner_shift(self) -> float:
        """Radial shift at the frame corner, as a fraction of half the frame width."""
        if not self.width:
            return 0.0
        r2 = 1.0 + (self.height / self.width) ** 2
        return abs(self.k1 * r2 + self.k2 * r2 ** 2) * np.sqrt(r2)

    def local_scale(self) -> float:
        """Destination pixels per source pixel at the frame centre."""
        centre = np.array([[self.width / 2, self.height / 2]])
        step = np.array([[1.0, 0.0], [0.0, 1.0]])
        mapped = self.apply(np.vstack([centre, centre + step]))
        jacobian = (mapped[1:] - mapped[0]).T
        return float(np.sqrt(abs(np.linalg.det(jacobian))))


@dataclass
class Registration:
    """The outcome of [`estimate_registration`][geotrax.utils.registration.estimate_registration].

    Attributes:
        model: The source -> destination map.
        method: `'magsac'` (stabilo's estimate as is), `'refit'` (refit over stabilo's matches,
            when no descriptors are available) or `'guided'` (refit over guided matches).
        num_keypoints: Keypoints detected as `(source, destination)`.
        magsac_inliers: Inliers of stabilo's MAGSAC++ estimate.
        magsac_matches: Filtered matches handed to MAGSAC++.
        inliers: Inliers of the final model, within the inlier threshold.
        candidates: Matches the final model was evaluated on.
        rms_px: RMS residual of the final inliers, in destination pixels.
        src_inliers: Source pixel positions of the final inliers, shape (N, 2).
        dst_inliers: Destination pixel positions of the final inliers, shape (N, 2); undistorted
            when the destination carried a distortion model.
        radial_note: Why the radial term was kept or dropped; empty when none was fitted.
        road_note: Whether the model was fitted to road features only; empty when that was not asked for.
    """

    model: PlanarModel
    method: str
    num_keypoints: tuple
    magsac_inliers: int
    magsac_matches: int
    inliers: int
    candidates: int
    rms_px: float
    src_inliers: np.ndarray = field(repr=False)
    dst_inliers: np.ndarray = field(repr=False)
    radial_note: str = ''
    road_note: str = ''

    def stats_text(self, names: tuple) -> str:
        """One-line summary for the log and the master -> orthophoto cache, e.g. `('master', 'ortho')`."""
        n_src, n_dst = self.num_keypoints
        text = (f"Keypoints in {names[0]} frame: {n_src}, in {names[1]}: {n_dst}. "
                f"Inliers: {self.magsac_inliers} out of {self.magsac_matches} matches")
        if self.method != 'magsac':
            text += (f"; refined ({self.method}): {self.inliers} inliers out of {self.candidates}, "
                     f"RMS {self.rms_px:.2f} px")
        if self.road_note:
            text += f"; {self.road_note}"
        if self.model.has_distortion:
            text += f"; radial k1={self.model.k1:+.5f}, k2={self.model.k2:+.5f}"
        if self.radial_note:
            text += f" ({self.radial_note})"
        return text


def inlier_coverage(points: np.ndarray, width: int, height: int, grid: int = 6, min_points: int = 3) -> dict:
    """Measure how much of a frame the inliers of a registration cover.

    A homography is pinned down only where its inliers lie: away from them it is extrapolated, and
    the georeferencing error grows with the distance to the nearest inlier.

    Args:
        points: Inlier positions in the frame, shape (N, 2).
        width: Frame width in pixels.
        height: Frame height in pixels.
        grid: Cells along the frame's longer side; the shorter side gets proportionally fewer.
        min_points: Inliers a cell needs to count as covered.

    Returns:
        `{'hull_share': ..., 'cell_share': ...}`: the share of the frame inside the convex hull
            of the inliers, and the share of grid cells holding at least `min_points` inliers.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    inside = points[(points[:, 0] >= 0) & (points[:, 0] <= width) & (points[:, 1] >= 0) & (points[:, 1] <= height)]
    hull_share = 0.0
    if len(inside) >= 3:
        hull = cv2.convexHull(inside.astype(np.float32))
        hull_share = float(cv2.contourArea(hull)) / (width * height)
    cols = grid if width >= height else max(1, round(grid * width / height))
    rows = grid if height > width else max(1, round(grid * height / width))
    counts, _, _ = np.histogram2d(inside[:, 1], inside[:, 0], bins=(rows, cols), range=((0, height), (0, width)))
    return {'hull_share': hull_share, 'cell_share': float((counts >= min_points).mean())}


def _descriptor_distances(src_desc: np.ndarray, dst_desc: np.ndarray) -> np.ndarray:
    """Distances between each source descriptor (n, D) and its candidates (n, K, D): L2, or Hamming for uint8."""
    if src_desc.dtype == np.uint8:
        return np.unpackbits(np.bitwise_xor(src_desc[:, None, :], dst_desc), axis=2).sum(axis=2).astype(np.float32)
    return np.linalg.norm(dst_desc.astype(np.float32) - src_desc[:, None, :].astype(np.float32), axis=2)


def guided_matches(src_pts: np.ndarray, src_desc: np.ndarray, dst_pts: np.ndarray, dst_desc: np.ndarray,
                   model: PlanarModel, radius: float, ratio: float, context_radius: float | None = None) -> tuple:
    """Match keypoints near where a model predicts them.

    Each source keypoint is mapped through `model`. Among the destination keypoints within
    `context_radius` of that position (at most
    [`GUIDED_CANDIDATES`][geotrax.utils.registration.GUIDED_CANDIDATES] nearest), the closest
    descriptor must pass Lowe's ratio test against the second closest, and must itself lie within
    `radius`. Restricting the search to a small window finds far more correct matches than a ratio
    test over the whole destination image, including in the parts of the frame where the global
    matching found too few. A wider context keeps the ratio test meaningful when the search radius
    is so small that a correct match is often the only keypoint inside it.

    Args:
        src_pts: Source keypoint positions, shape (N, 2).
        src_desc: Source descriptors, shape (N, D); uint8 descriptors are compared by Hamming distance.
        dst_pts: Destination keypoint positions, shape (M, 2).
        dst_desc: Destination descriptors, shape (M, D).
        model: The current source -> destination map.
        radius: Search radius in destination pixels.
        ratio: Lowe's ratio threshold.
        context_radius: Neighbourhood of the ratio test in destination pixels; at least `radius`
            (the default).

    Returns:
        `(src_idx, dst_idx)`: integer arrays indexing the matched source and destination keypoints.
    """
    if len(src_pts) == 0 or len(dst_pts) < 2:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    predicted = model.apply(src_pts)
    finite = np.isfinite(predicted).all(axis=1)
    context_radius = max(radius, context_radius or radius)
    tree = cKDTree(dst_pts)
    k = min(GUIDED_CANDIDATES, len(dst_pts))
    src_found, dst_found = [], []
    candidates_all = np.flatnonzero(finite)
    for start in range(0, len(candidates_all), GUIDED_CHUNK):
        rows = candidates_all[start:start + GUIDED_CHUNK]
        position_dist, idx = tree.query(predicted[rows], k=k, distance_upper_bound=context_radius)
        position_dist, idx = position_dist.reshape(len(rows), k), idx.reshape(len(rows), k)
        valid = idx < len(dst_pts)
        enough = valid.sum(axis=1) >= 2
        if not enough.any():
            continue
        rows, idx, valid, position_dist = rows[enough], idx[enough], valid[enough], position_dist[enough]
        dist = _descriptor_distances(src_desc[rows], dst_desc[np.where(valid, idx, 0)])
        dist[~valid] = np.inf
        order = np.argsort(dist, axis=1)[:, :2]
        best = np.take_along_axis(dist, order, axis=1)
        nearby = np.take_along_axis(position_dist, order[:, :1], axis=1)[:, 0] <= radius
        accepted = (best[:, 0] < ratio * best[:, 1]) & nearby
        src_found.append(rows[accepted])
        dst_found.append(idx[accepted, order[accepted, 0]])
    if not src_found:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(src_found), np.concatenate(dst_found)


def fit_planar_model(src: np.ndarray, dst: np.ndarray, initial: PlanarModel, radial: bool,
                     f_scale: float) -> PlanarModel:
    """Robustly fit a homography, optionally with a radial term, to point correspondences.

    Minimises the soft-L1 loss of the destination-pixel residuals (scipy `least_squares`), from
    `initial`, in normalised coordinates for conditioning.

    Args:
        src: Source pixel positions, shape (N, 2), N >= 4 (N >= 5 with `radial`).
        dst: Destination pixel positions, shape (N, 2).
        initial: Starting model; also supplies the frame size the radial term is defined on.
        radial: Fit `k1` and `k2` as well; otherwise they are fixed at zero.
        f_scale: Residual (destination pixels) at which the loss turns from quadratic to linear.

    Returns:
        The fitted model.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    width, height = initial.width, initial.height
    half_width = width / 2
    dst_mean = dst.mean(axis=0)
    dst_scale = max(np.sqrt(((dst - dst_mean) ** 2).sum(axis=1).mean() / 2), 1e-9)
    to_dst_norm = np.array([[1 / dst_scale, 0, -dst_mean[0] / dst_scale], [0, 1 / dst_scale, -dst_mean[1] / dst_scale],
                            [0, 0, 1]])
    to_src_norm = np.array([[1 / half_width, 0, -1], [0, 1 / half_width, -height / width], [0, 0, 1]])
    h_norm = to_dst_norm @ initial.homography @ np.linalg.inv(to_src_norm)
    h_norm /= h_norm[2, 2]
    q = (src - [width / 2, height / 2]) / half_width
    r2 = (q ** 2).sum(axis=1, keepdims=True)
    dst_norm = project(to_dst_norm, dst)

    def residuals(params: np.ndarray) -> np.ndarray:
        k1, k2 = (params[8], params[9]) if radial else (0.0, 0.0)
        mapped = project(np.append(params[:8], 1.0).reshape(3, 3), q * (1 + k1 * r2 + k2 * r2 ** 2))
        return ((mapped - dst_norm) * dst_scale).ravel()

    x0 = np.r_[h_norm.ravel()[:8], [initial.k1, initial.k2] if radial else []]
    result = least_squares(residuals, x0, loss='soft_l1', f_scale=f_scale, x_scale='jac')
    homography = np.linalg.inv(to_dst_norm) @ np.append(result.x[:8], 1.0).reshape(3, 3) @ to_src_norm
    k1, k2 = (float(result.x[8]), float(result.x[9])) if radial else (0.0, 0.0)
    return PlanarModel(homography / homography[2, 2], k1, k2, width, height)


def _residuals(model: PlanarModel, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Destination-pixel distances between mapped source positions and their matches."""
    return np.linalg.norm(model.apply(src) - dst, axis=1)


def _guided_refit(features: tuple, model: PlanarModel, radial: bool, radii: list, ratio: float,
                  threshold: float, dst_keep: np.ndarray | None = None) -> tuple:
    """Alternate guided matching and robust refitting over shrinking search radii.

    `radii` are in source pixels; each is mapped to destination pixels by the model's local scale and
    held at least at `threshold`, so a low-resolution frame does not search inside the keypoint noise.
    `dst_keep` (a boolean per destination keypoint) limits the fit to the matches of those keypoints;
    the matching itself always sees all of them, so its ratio test is unaffected.
    Returns `(model, src, dst)`: the final model and the guided matches of the last radius.
    """
    src_pts, src_desc, dst_pts, dst_desc = features
    min_points = 5 if radial else 4
    src = dst = np.empty((0, 2))
    context_src_px = max(radii)
    for step, radius_src_px in enumerate(radii):
        scale = model.local_scale()
        radius = max(radius_src_px * scale, threshold)
        src_idx, dst_idx = guided_matches(src_pts, src_desc, dst_pts, dst_desc, model, radius, ratio,
                                          context_radius=context_src_px * scale)
        if dst_keep is not None:
            kept = dst_keep[dst_idx]
            src_idx, dst_idx = src_idx[kept], dst_idx[kept]
        if len(src_idx) < min_points:
            break
        src, dst = src_pts[src_idx], dst_pts[dst_idx]
        cutoff = 2 * radius if step == 0 else threshold
        for _ in range(REFITS_PER_RADIUS):
            close = _residuals(model, src, dst) < cutoff
            if close.sum() < min_points:
                break
            model = fit_planar_model(src[close], dst[close], model, radial, threshold / 3)
    return model, src, dst


def _truncated_score(model: PlanarModel, src: np.ndarray, dst: np.ndarray, threshold: float) -> float:
    """Mean squared residual with each residual capped at `threshold` (the MSAC cost), averaged per grid cell first.

    The source frame is divided into SCORE_GRID cells along its width, and every cell with at least
    SCORE_CELL_MATCHES matches counts the same. A mean over the matches would be decided by the frame
    centre, where most of them lie and lens distortion hardly shows.
    """
    cost = np.minimum(_residuals(model, src, dst), threshold) ** 2
    cells = np.floor(src / (model.width / SCORE_GRID)).astype(int)
    _, cell, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    means = np.bincount(cell.ravel(), cost) / count
    filled = count >= SCORE_CELL_MATCHES
    return float(means[filled].mean() if filled.any() else cost.mean())


def estimate_registration(img_src: np.ndarray, img_dst: np.ndarray, logger: logging.Logger,
                          refinement: dict | None = None, distortion: dict | None = None,
                          dst_model: PlanarModel | None = None,
                          on_road: Callable[[np.ndarray], np.ndarray] | None = None,
                          **stabilizer_kwargs: Any) -> Registration | None:
    """Register two images, optionally refining stabilo's estimate over the whole frame.

    Starts from the same MAGSAC++ homography as
    [`estimate_homography`][geotrax.utils.registration.estimate_homography]. With refinement
    enabled it then alternates guided matching
    ([`guided_matches`][geotrax.utils.registration.guided_matches]) and a robust refit
    ([`fit_planar_model`][geotrax.utils.registration.fit_planar_model]) over shrinking search
    radii. MAGSAC++ keeps the largest consensus it finds, which can cover only part of the frame;
    guided matching adds the correct matches elsewhere, so the map is fitted where it is used. The
    refit can also estimate the radial lens distortion of the source camera, which a homography
    cannot follow: the destination is taken as distortion-free (an orthophoto, or a master frame
    after its own distortion has been removed through `dst_model`).

    With `on_road`, the refined model is then fitted once more, to the matches on the road alone.
    Rooftops and trees stand above the ground, so towards the frame edges they are displaced
    outwards, which partly cancels barrel distortion and tilts a fit over all features away from the
    plane the vehicles drive on. Few features on the road, or features in only one part of it, would
    leave the rest of the map to extrapolation. So the features beside a stretch of the visible road
    without inliers within [`ROAD_REACH`][geotrax.utils.registration.ROAD_REACH] are used too, and
    the whole-frame fit is kept when the road has fewer than
    [`MIN_ROAD_INLIERS`][geotrax.utils.registration.MIN_ROAD_INLIERS] inliers, when they span less
    than [`MIN_ROAD_HULL_SHARE`][geotrax.utils.registration.MIN_ROAD_HULL_SHARE] of the frame, when
    more than [`MAX_BARE_ROAD_SHARE`][geotrax.utils.registration.MAX_BARE_ROAD_SHARE] of the visible
    road is still without any nearby, or when it agrees with the matches on the road as well as the
    fit to the road does.

    Args:
        img_src: Source image (a video frame or master frame).
        img_dst: Destination image (a master frame or orthophoto).
        logger: Receives the progress and warnings.
        refinement: The `georef.refinement` block: `enabled`, `search_radii_pct` (percent of the
            source frame's width, so the defaults suit any resolution),
            `guided_ratio`, `threshold_px` (destination pixels; null = `ransac_epipolar_threshold`).
            None or disabled returns stabilo's estimate unchanged.
        distortion: The `georef.distortion` block: `mode` (one of
            [`DISTORTION_MODES`][geotrax.utils.registration.DISTORTION_MODES]),
            `min_improvement` and `min_hull_share` (used by `auto`). Needs refinement.
        dst_model: The destination camera's distortion, removed from the destination keypoints
            first, so the result maps to undistorted destination pixels. Only its `k1`, `k2`,
            `width` and `height` are used.
        on_road: Tells which destination positions lie on the road: takes positions of shape (N, 2),
            in (undistorted) destination pixels, and returns N booleans. None fits all features.
            Needs refinement and a detector with descriptors.
        **stabilizer_kwargs: Passed to stabilo as in
            [`estimate_homography`][geotrax.utils.registration.estimate_homography].

    Returns:
        The [`Registration`][geotrax.utils.registration.Registration], or None when stabilo
            found no homography.

    Raises:
        ValueError: From stabilo, for an invalid parameter combination, or for an unknown
            distortion mode.
        RuntimeError: From a learning-based detector that runs out of memory.
    """
    refinement = refinement or {}
    distortion = distortion or {}
    mode = distortion.get('mode', 'none') or 'none'
    if mode not in DISTORTION_MODES:
        raise ValueError(f"Unknown distortion mode '{mode}'; choose one of {list(DISTORTION_MODES)}.")

    stabilizer = _run_stabilizer(img_src, img_dst, logger, stabilizer_kwargs)
    if stabilizer is None:
        return None
    height, width = img_src.shape[:2]
    n_dst_kpts, n_src_kpts = stabilizer.get_cur_num_keypoints()
    magsac_inliers = stabilizer.get_cur_inliers_count()
    magsac_matches = stabilizer.get_cur_num_matches()
    src_matched, dst_matched, mask = stabilizer.get_cur_matches()
    threshold = refinement.get('threshold_px') or stabilizer.get_ransac_reproj_threshold()
    homography = stabilizer.get_cur_trans_matrix()

    if not refinement.get('enabled', False):
        if mode != 'none':
            logger.warning("Lens distortion is estimated only with refinement enabled (cfg -> georef -> refinement -> "
                           "enabled); fitting no radial term.")
        model = PlanarModel(homography / homography[2, 2], 0.0, 0.0, width, height)
        src_in, dst_in = src_matched[mask].astype(np.float64), dst_matched[mask].astype(np.float64)
        rms = float(np.sqrt(np.mean(_residuals(model, src_in, dst_in) ** 2))) if len(src_in) else float('nan')
        return Registration(model, 'magsac', (n_src_kpts, n_dst_kpts), magsac_inliers, magsac_matches,
                            int(mask.sum()), magsac_matches, rms, src_in, dst_in)

    def to_dst(points: np.ndarray) -> np.ndarray:
        return dst_model.undistort(points) if dst_model is not None and dst_model.has_distortion else \
            np.asarray(points, dtype=np.float64)

    src_matched = src_matched.astype(np.float64)
    dst_matched = to_dst(dst_matched)
    if dst_model is not None and dst_model.has_distortion:
        refit_h, refit_mask = cv2.findHomography(src_matched, dst_matched, cv2.USAC_MAGSAC, threshold,
                                                 maxIters=10000, confidence=0.999999)
        if refit_h is not None:
            homography, mask = refit_h, refit_mask.ravel().astype(bool)
    model = PlanarModel(homography / homography[2, 2], 0.0, 0.0, width, height)

    src_features, dst_features = stabilizer.get_cur_features(), stabilizer.get_ref_features()
    radii = [pct / 100 * width for pct in refinement.get('search_radii_pct') or DEFAULT_SEARCH_RADII_PCT]
    ratio = refinement.get('guided_ratio', 0.8)
    if src_features is None or dst_features is None:
        if mode != 'none':
            logger.warning("The registration detector provides no descriptors (detector-free 'loftr'), so guided "
                           "matching and the radial term are skipped; refitting over its own matches.")
        src, dst = src_matched, dst_matched
        model = fit_planar_model(src[mask], dst[mask], model, False, threshold)
        method, note, road_note = 'refit', '', ''
    else:
        features = (src_features[0].astype(np.float64), src_features[1],
                    to_dst(dst_features[0]), dst_features[1])
        model, src, dst = _guided_refit(features, model, False, radii, ratio, threshold)
        method, note, road_note = 'guided', '', ''
        if len(src) < 4:
            logger.warning("Guided matching found too few matches; keeping the MAGSAC++ estimate.")
            src, dst = src_matched, dst_matched
        else:
            plain_model = radial_model = model
            if mode != 'none':
                radial_model, radial_src, radial_dst = _guided_refit(features, model, True, radii, ratio, threshold)
                model, src, dst, note = _choose_radial(model, src, dst, radial_model, radial_src, radial_dst, mode,
                                                       distortion, threshold, logger)
            if on_road is not None:
                road_fit = _fit_to_road(features, model, plain_model, radial_model, on_road, radii, ratio,
                                        threshold, mode, distortion, logger)
                road_note = road_fit[-1]
                if road_fit[0] is not None:
                    model, src, dst, note = road_fit[:4]

    residuals = _residuals(model, src, dst)
    inliers = residuals < threshold
    rms = float(np.sqrt(np.mean(residuals[inliers] ** 2))) if inliers.any() else float('nan')
    return Registration(model, method, (n_src_kpts, n_dst_kpts), magsac_inliers, magsac_matches, int(inliers.sum()),
                        len(src), rms, src[inliers], dst[inliers], note, road_note)


def _fit_to_road(features: tuple, whole: PlanarModel, plain_start: PlanarModel, radial_start: PlanarModel,
                 on_road: Callable[[np.ndarray], np.ndarray], radii: list, ratio: float, threshold: float, mode: str,
                 distortion: dict, logger: logging.Logger) -> tuple:
    """Refit a whole-frame model to the matches on the road, unless they pin the map down too poorly.

    The first fit uses the matches on the road alone. If parts of the visible road lie beyond
    ROAD_REACH of its inliers, the fit is repeated with the features beside those parts added. The
    second fit is used even if it agrees less closely with the road, since no match can show how far
    off the first one is where the road is bare.

    Returns `(model, src, dst, radial_note, road_note)`. The matches returned are those of all
    features around the road model, so its inliers show where in the frame the model holds, not only
    where it was fitted. `model` is None when `whole`, the whole-frame fit, is kept; `road_note`
    says why.

    Candidates are compared by `_truncated_score` over the matches on the road that any of them finds,
    with every stretch of visible road without inliers nearby counted as the worst score. Without
    that, a model that agrees closely with the road in one part of the frame would beat one that
    agrees with all of it.

    With `mode` auto, the radial term is kept here unless it makes that score worse. The larger
    `min_improvement` guards against parallax passing for lens distortion, which features on the road
    do not have. `min_hull_share` applies only when `whole` has no radial term: dropping a term the
    whole frame supports would leave a homography that fits the road worse than `whole` does.

    Only the source keypoints that `whole` maps to within twice the largest search radius of the
    destination keypoints fitted to are matched, which gives the same fit several times faster.
    """
    road = on_road(features[2])
    limits = {**distortion, 'min_improvement': 0.0}
    if whole.has_distortion:
        limits['min_hull_share'] = 0.0

    def nearby(keep: np.ndarray) -> tuple:
        if not keep.any():
            return features
        distance, _ = cKDTree(features[2][keep]).query(whole.apply(features[0]))
        near = distance < 2 * max(radii) * whole.local_scale()
        return features[0][near], features[1][near], features[2], features[3]

    def matches_of(model: PlanarModel, among: tuple) -> tuple:
        scale = model.local_scale()
        src_idx, dst_idx = guided_matches(*among, model, max(radii[-1] * scale, threshold), ratio,
                                          context_radius=max(radii) * scale)
        src, dst = among[0][src_idx], among[2][dst_idx]
        return src, dst, road[dst_idx], _residuals(model, src, dst) < threshold

    near_road = nearby(road)

    def assess(model: PlanarModel) -> dict:
        src, dst, on, agree = matches_of(model, near_road)
        inliers = src[on & agree]
        beside, bare = _features_beside_bare_road(features[2], whole, on_road, inliers)
        return {'model': model, 'src': src[on], 'dst': dst[on], 'inliers': inliers, 'beside': beside, 'bare': bare}

    def scores(*candidates: dict) -> tuple:
        src = np.vstack([c['src'] for c in candidates])
        dst = np.vstack([c['dst'] for c in candidates])
        miss = threshold ** 2
        return tuple(c['bare'] * miss + (1 - c['bare']) * _truncated_score(c['model'], src, dst, threshold)
                     if len(src) else miss for c in candidates)

    def better(candidate: dict, than: dict) -> bool:
        ours, theirs = scores(candidate, than)
        return ours < theirs

    def fit(keep: np.ndarray) -> tuple:
        among = nearby(keep)
        model, src, dst = _guided_refit(among, plain_start, False, radii, ratio, threshold, keep)
        plain = assess(model)
        if mode == 'none':
            return plain, ''
        start = radial_start if radial_start.corner_shift() <= MAX_RADIAL_SHIFT else plain_start
        radial = None
        for _ in range(MAX_ROAD_REFITS):
            model, radial_src, radial_dst = _guided_refit(among, start, True, radii, ratio, threshold, keep)
            refitted = assess(model)
            plausible = model.corner_shift() <= MAX_RADIAL_SHIFT
            if radial is not None and not (plausible and better(refitted, than=radial)):
                break
            radial, matches, start = refitted, (radial_src, radial_dst), model
            if not plausible:
                break
        agreeing = None
        if not whole.has_distortion:
            frame_src, _, _, agree = matches_of(radial['model'], features)
            agreeing = frame_src[agree]
        chosen, _, _, note = _choose_radial(plain['model'], src, dst, radial['model'], *matches, mode, limits,
                                            threshold, logger, agreeing, scores(plain, radial))
        return (radial if chosen is radial['model'] else plain), note

    def kept(reason: str) -> tuple:
        return None, None, None, '', f'whole-frame fit kept: {reason}'

    best, note = fit(road)
    filled = best['bare']
    if filled:
        best, note = fit(road | best['beside'])

    count = len(best['inliers'])
    if count < MIN_ROAD_INLIERS:
        return kept(f'only {count} inliers on the road')
    if best['bare'] > MAX_BARE_ROAD_SHARE:
        return kept(f"{best['bare']:.0%} of the visible road has no inliers nearby")
    hull = inlier_coverage(best['inliers'], whole.width, whole.height)['hull_share']
    if hull < MIN_ROAD_HULL_SHARE:
        return kept(f'the inliers on the road span only {hull:.0%} of the frame')
    if not better(best, than=assess(whole)):
        return kept('it agrees with the features on the road as well as a fit to them does')

    road_note = f'fitted to {count} inliers on the road'
    if filled:
        road_note += f', and to features beside the {filled:.0%} of it without any'
    src, dst, _, _ = matches_of(best['model'], features)
    return best['model'], src, dst, note, road_note


def _features_beside_bare_road(dst_points: np.ndarray, model: PlanarModel, on_road: Callable[[np.ndarray], np.ndarray],
                               road_inliers: np.ndarray) -> tuple:
    """Find the destination keypoints near the visible road that has no inlier within ROAD_REACH.

    `road_inliers` are source positions. Returns a boolean per destination keypoint, True within
    ROAD_REACH of such a bare stretch, and the share of the visible road that is bare.
    """
    step = model.width / ROAD_SAMPLES
    xs, ys = np.meshgrid(np.arange(step / 2, model.width, step), np.arange(step / 2, model.height, step))
    frame = np.column_stack((xs.ravel(), ys.ravel()))
    visible = frame[on_road(model.apply(frame))]
    reach = ROAD_REACH * model.width
    bare = visible
    if len(road_inliers) and len(visible):
        bare = visible[cKDTree(road_inliers).query(visible)[0] > reach]
    if not len(bare):
        return np.zeros(len(dst_points), dtype=bool), 0.0
    distance, _ = cKDTree(model.apply(bare)).query(dst_points, distance_upper_bound=reach * model.local_scale())
    return np.isfinite(distance), len(bare) / len(visible)


def _choose_radial(plain: PlanarModel, plain_src: np.ndarray, plain_dst: np.ndarray, radial: PlanarModel,
                   radial_src: np.ndarray, radial_dst: np.ndarray, mode: str, distortion: dict, threshold: float,
                   logger: logging.Logger, hull_points: np.ndarray | None = None,
                   scores: tuple | None = None) -> tuple:
    """Keep the radial model or fall back to the plain one; returns `(model, src, dst, note)`.

    `hull_points` are the source positions whose hull is held against `min_hull_share`; by default
    the inliers of the radial model among its own matches. `scores` are those of the plain and the
    radial model, lower being better; by default `_truncated_score` over the matches of both.
    """
    plain_choice = (plain, plain_src, plain_dst)
    if len(radial_src) < 5:
        return (*plain_choice, 'radial term dropped: too few guided matches')
    shift = radial.corner_shift()
    if shift > MAX_RADIAL_SHIFT:
        logger.warning(f"The fitted radial term shifts the frame corners by {shift:.1%} of half the frame width, "
                       f"beyond {MAX_RADIAL_SHIFT:.0%}: not a plausible lens, so it is dropped.")
        return (*plain_choice, f'radial term dropped: implausible corner shift {shift:.1%}')
    if mode == 'estimate':
        return radial, radial_src, radial_dst, 'radial term estimated'

    if scores is None:
        src = np.vstack([plain_src, radial_src])
        dst = np.vstack([plain_dst, radial_dst])
        scores = _truncated_score(plain, src, dst, threshold), _truncated_score(radial, src, dst, threshold)
    plain_score, radial_score = scores
    gain = 1.0 - radial_score / plain_score if plain_score > 0 else 0.0
    if hull_points is None:
        hull_points = radial_src[_residuals(radial, radial_src, radial_dst) < threshold]
    hull = inlier_coverage(hull_points, radial.width, radial.height)['hull_share']
    min_gain = distortion.get('min_improvement', 0.03)
    min_hull = distortion.get('min_hull_share', 0.4)
    if gain < min_gain:
        return (*plain_choice, f'radial term dropped: score improves {gain:.1%} < {min_gain:.0%}')
    if hull < min_hull:
        return (*plain_choice, f'radial term dropped: inliers span {hull:.0%} of the frame < {min_hull:.0%}')
    return radial, radial_src, radial_dst, f'radial term kept: score improves {gain:.1%}'
