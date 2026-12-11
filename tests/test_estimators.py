import numpy as np
import pytest

from synapse_qfi.beacon_optimizer import perimeter_candidates
from synapse_qfi.benchmark import (
    reference_floorplan,
    reference_trajectory,
    tracking_metrics,
)
from synapse_qfi.environment import Floorplan, MagneticAnomaly, RicianChannel, Wall
from synapse_qfi.estimators import (
    PhaseBayesTracker,
    RadioMap,
    rssi_ekf,
    rssi_trilateration,
)
from synapse_qfi.quantum_sensor import EquatorialReadout, QuantumProbe


@pytest.fixture
def model():
    floor = Floorplan(
        (7.0, 6.0), walls=(Wall((3, 0), (3, 1.75)),),
        anomalies=(MagneticAnomaly((4, 3), 5, 1.2),),
    )
    beacons = np.array([[0.45, 0.45], [6.50, 0.45], [6.50, 5.55], [0.45, 5.55]])
    return RadioMap(floor, RicianChannel(), beacons)


def test_trilateration_recovers_static_position_from_known_link_means(model):
    point = np.array([2.15, 3.2])
    means, _ = model.channel.rssi_moments(model.links(point))
    np.testing.assert_allclose(rssi_trilateration(model, means), point, atol=1e-4)


@pytest.mark.parametrize("moving", [False, True])
def test_seeded_estimators_converge_on_static_and_moving_paths(model, moving):
    dt = 0.12
    steps = 36
    point = np.array([1.25, 2.15])
    end = np.array([5.4, 4.2]) if moving else point
    truth = np.linspace(point, end, steps)
    links = model.links(truth)
    rssi = model.channel.sample_rssi(links, np.random.default_rng(123))
    probe, readout = QuantumProbe(), EquatorialReadout()
    response = probe.response(model.floor, truth, links)
    counts = readout.sample(response, np.random.default_rng(124))
    trilateration = rssi_trilateration(model, rssi)
    ekf = rssi_ekf(model, rssi, dt, trilateration[0])
    phase = PhaseBayesTracker(model, probe, readout, particles=256).track(
        rssi, counts, dt, np.random.default_rng(125),
    )
    assert tracking_metrics(truth, trilateration)["rmse_m"] < 1.0
    assert tracking_metrics(truth, ekf)["rmse_m"] < 0.8
    assert tracking_metrics(truth, phase)["rmse_m"] < 0.08
    assert np.linalg.norm(phase[-1] - truth[-1]) < 0.04


def test_product_probe_initializes_near_wall_visibility_boundary():
    floor = reference_floorplan()
    candidates = perimeter_candidates(floor.size_m, 24, 0.55)
    model = RadioMap(floor, RicianChannel(), candidates[[4, 10, 16, 22]])
    probe, readout = QuantumProbe(mode="product"), EquatorialReadout()
    truth = reference_trajectory(200)
    links = model.links(truth)
    rssi = model.channel.sample_rssi(links, np.random.default_rng(np.random.SeedSequence([1729, 0])))
    counts = readout.sample(
        probe.response(floor, truth, links), np.random.default_rng(np.random.SeedSequence([1729, 1])),
    )
    estimate = PhaseBayesTracker(model, probe, readout, particles=256).track(
        rssi[:1], counts[:1], dt_s=0.1, rng=np.random.default_rng(1729),
    )
    np.testing.assert_allclose(estimate[0], truth[0], atol=0.025)
