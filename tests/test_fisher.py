import numpy as np
import pytest

from synapse_qfi.beacon_optimizer import (
    design_score,
    optimize_beacons,
    perimeter_candidates,
)
from synapse_qfi.environment import Floorplan, MagneticAnomaly, RicianChannel, cell_grid
from synapse_qfi.fisher_bounds import (
    classical_fim,
    cramer_rao,
    density_qfim,
    quantum_fim,
)
from synapse_qfi.quantum_sensor import EquatorialReadout, QuantumProbe, probe_density


@pytest.mark.parametrize("mode", ["bell", "product"])
def test_block_qfim_matches_sld_spectral_solver(mode):
    floor = Floorplan((8, 7, 4), anomalies=(MagneticAnomaly((3, 2, 1), 5, 1.0),))
    channel = RicianChannel(noise_floor_dbm=-65)
    point = np.array([3.1, 2.3, 1.3])
    beacons = [[1, 1, 1], [5, 4, 3], [6, 1, 2]]
    probe = QuantumProbe(mode=mode)
    response = probe.response(floor, point, channel.evaluate(floor, point, beacons))
    numerical = sum(
        density_qfim(*probe_density(
            response.phase[link, block], response.visibility[link, block],
            response.phase_gradient[link, block], response.visibility_gradient[link, block], qubits,
        ))
        for link in range(len(beacons))
        for block, qubits in enumerate(probe.block_qubits)
    )
    analytic = quantum_fim(response)
    np.testing.assert_allclose(analytic, numerical, rtol=1e-12)
    np.testing.assert_allclose(analytic, analytic.T, atol=1e-12)
    assert np.linalg.eigvalsh(analytic).min() > 0


def test_probe_phase_and_visibility_derivatives():
    floor = Floorplan((8, 7), anomalies=(MagneticAnomaly((3, 2), -3, 1.2),))
    channel = RicianChannel(noise_floor_dbm=-60)
    probe = QuantumProbe()
    beacon = [[1, 1], [5, 4]]
    point = np.array([3.1, 2.3])

    def response(position):
        return probe.response(floor, position, channel.evaluate(floor, position, beacon))

    center = response(point)
    delta = np.eye(2) * 1e-5
    low, high = response(point - delta), response(point + delta)
    numeric_phase = np.moveaxis(high.phase - low.phase, 0, -1) / 2e-5
    numeric_visibility = np.moveaxis(high.visibility - low.visibility, 0, -1) / 2e-5
    np.testing.assert_allclose(center.phase_gradient, numeric_phase, atol=1e-8)
    np.testing.assert_allclose(center.visibility_gradient, numeric_visibility, atol=1e-9)


def test_same_preparation_classical_information_and_crb_hierarchy():
    floor = Floorplan((8, 7), anomalies=(MagneticAnomaly((3, 2), 4, 1.0),))
    beacons = [[0.5, 0.5], [7.5, 0.5], [7.5, 6.5], [0.5, 6.5]]
    grid, _ = cell_grid(floor, 0.7)
    response = QuantumProbe().response(floor, grid, RicianChannel().evaluate(floor, grid, beacons))
    readout = EquatorialReadout(shots_per_axis=21)
    quantum = quantum_fim(response, readout.preparations)
    classical = classical_fim(response, readout)
    assert np.linalg.eigvalsh(quantum - classical).min() >= -1e-9
    covariance_difference = cramer_rao(classical).covariance - cramer_rao(quantum).covariance
    assert np.linalg.eigvalsh(covariance_difference).min() >= -1e-12


def test_pure_state_and_unidentifiable_coordinate():
    density, derivative = probe_density(0.4, 1.0, [3.0, 0.0], [0.0, 0.0], qubits=2)
    information = density_qfim(density, derivative)
    np.testing.assert_allclose(information, [[9.0, 0], [0, 0]], atol=1e-12)
    bound = cramer_rao(information)
    assert bound.rank == 1
    assert np.isinf(bound.trace)
    assert np.isnan(bound.covariance).all()


@pytest.mark.parametrize("criterion", ["logdet", "trace"])
def test_exchange_is_no_worse_than_uniform_and_reaches_exchange_optimum(criterion):
    floor = Floorplan((8, 7), anomalies=(MagneticAnomaly((2.0, 2.0), 7, 1.0),))
    grid, _ = cell_grid(floor, 0.8)
    candidates = perimeter_candidates(floor.size_m, 12, 0.5)
    links = RicianChannel().evaluate(floor, grid, candidates)
    response = QuantumProbe().response(floor, grid, links)
    information = quantum_fim(response, per_link=True)
    placement = optimize_beacons(information, 3, criterion, exhaustive_limit=0)
    assert placement.method == "exchange"
    assert len(set(placement.indices)) == 3
    assert placement.score >= placement.baseline_score
    for removed in placement.indices:
        remaining = [index for index in placement.indices if index != removed]
        for added in set(range(len(candidates))) - set(placement.indices):
            neighbor = information[:, [*remaining, added]].sum(axis=1)
            assert design_score(neighbor, criterion) <= placement.score + 1e-12


@pytest.mark.parametrize("criterion", ["logdet", "trace"])
def test_exhaustive_placement_selects_independent_directions(criterion):
    candidates = np.array([np.diag([5, 0]), np.diag([0, 6]), np.diag([2, 0]), np.diag([0, 2])])
    placement = optimize_beacons(candidates[None, ...], 2, criterion)
    assert placement.method == "exhaustive"
    assert placement.indices == (0, 1)
    assert placement.score > placement.baseline_score
