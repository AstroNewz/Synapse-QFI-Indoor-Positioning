import numpy as np

from synapse_qfi.environment import Floorplan, MagneticAnomaly, RicianChannel, Wall
from synapse_qfi.quantum_sensor import rician_visibility


def test_wall_loss_accumulates_and_grazing_links_count():
    floor = Floorplan((7, 6), (Wall((2, 1), (2, 5)), Wall((4, 1), (4, 5), loss_db=15)))
    start = np.array([0.5, 3.0])
    endpoints = np.array([[1.0, 3.0], [3.0, 3.0], [5.0, 3.0]])
    np.testing.assert_array_equal(floor.wall_loss(start, endpoints), [0, 12, 27])
    wall = floor.walls[0]
    assert wall.intersects([2.0, 0.0], [2.0, 1.0])
    assert not wall.intersects([2.1, 0.0], [2.1, 5.0])
    assert not floor.contains([2.0, 2.0])


def test_wall_prism_respects_height_and_vertical_links():
    wall = Wall((2, 1), (2, 5), base_m=0.2, height_m=2.0)
    starts = [[0, 2, 3], [0, 2, 3], [2, 2, 0], [0, 2, 0]]
    ends = [[4, 2, 3], [4, 2, 0], [2, 2, 3], [4, 2, 0]]
    np.testing.assert_array_equal(wall.intersects(starts, ends), [False, True, True, False])


def test_signed_geomagnetic_anomaly_and_spatial_derivatives_in_3d():
    floor = Floorplan(
        (7, 6, 4), anomalies=(MagneticAnomaly((2, 3, 1), -6, 0.8),), background_ut=45,
    )
    field, gradient = floor.magnetic_field(np.array([[2, 3, 1], [2.8, 3, 1], [7, 6, 4]]))
    assert field[0] == 39
    np.testing.assert_array_equal(gradient[0], np.zeros(3))
    assert field[0] < field[1] < field[2] <= 45
    point = np.array([2.4, 2.9, 1.4])
    offsets = np.eye(3) * 1e-5
    finite_difference = (floor.magnetic_field(point + offsets)[0] - floor.magnetic_field(point - offsets)[0]) / 2e-5
    np.testing.assert_allclose(floor.magnetic_field(point)[1], finite_difference, atol=1e-8)


def test_rician_power_and_phase_moments_match_sampled_channel():
    floor = Floorplan((7, 6), (Wall((3, 0), (3, 6)),))
    channel = RicianChannel(noise_floor_dbm=-62)
    links = channel.evaluate(floor, [2, 2], [[1, 1], [5, 2]])
    assert links.rician_k[0] > links.rician_k[1]
    assert links.power_dbm[0] > links.power_dbm[1]
    samples = channel.sample_channel(links, np.random.default_rng(8), snapshots=80_000)
    expected_power = 10 ** (links.power_dbm / 10) + 10 ** (channel.noise_floor_dbm / 10)
    np.testing.assert_allclose(np.mean(np.abs(samples) ** 2, axis=-1), expected_power, rtol=0.015)
    phasor = np.mean(samples / np.abs(samples), axis=-1)
    np.testing.assert_allclose(np.abs(phasor), rician_visibility(links.phase_k)[0], atol=0.008)


def test_link_power_gradients_and_near_field_clamp():
    floor = Floorplan((7, 6, 4))
    channel = RicianChannel()
    beacons = [[4, 3, 2], [1.05, 2, 1]]
    point = np.array([1, 2, 1])
    offsets = np.eye(3) * 1e-5
    left = channel.evaluate(floor, point - offsets, beacons).power_dbm
    right = channel.evaluate(floor, point + offsets, beacons).power_dbm
    gradient = channel.evaluate(floor, point, beacons).power_gradient
    np.testing.assert_allclose(gradient, ((right - left) / 2e-5).T, atol=1e-8)
    np.testing.assert_array_equal(gradient[1], np.zeros(3))
