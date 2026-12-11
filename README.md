# Synapse

Quantum Fisher information (QFI) optimal beacon placement and phase-based indoor positioning under multipath and geomagnetic anomalies.

Ishan Narayan Shukla, Department of Computer Science & Engineering, IIIT Manipur.

Synapse evaluates where to place indoor beacons when concrete walls attenuate the radio links, diffuse multipath reduces RF phase contrast, and a mapped magnetic field contributes a spatially varying Larmor phase.

## Reproduce the benchmark

Use Python 3.12 with the versions in `requirements.txt`. Create a virtual environment with `python -m venv .venv` and use its interpreter for the commands below. Its executable is `.venv/bin/python` on POSIX and `.venv\Scripts\python.exe` on Windows.

```sh
python -m pip install -r requirements.txt -e .
python scripts/run_simulation.py
python scripts/generate_figures.py --update-readme
python -m pytest
```

The simulation writes the configuration and metrics to `results/summary.json` and the tracking metrics to `results/summary.csv`. `results/bounds.csv` stores the local bounds by grid cell. `results/tracking.csv` stores the reference and estimated positions and their Euclidean errors for each frame. The figure script reads those files and renders the PNGs in `assets/` at 300 DPI. Its `--check-readme` option checks the benchmark tables against the saved summary.

The default run evaluates the Bell probe under D-optimal placement. The following command evaluates the product probe under A-optimal placement.

```sh
python scripts/run_simulation.py --probe product --criterion trace --output results/product-trace
python scripts/generate_figures.py --results results/product-trace --assets assets/product-trace
```

## Channel and probes

The geometry engine uses finite-width concrete partitions in 2D and finite-height prisms in 3D. Intersected partitions add fixed attenuation in dB. A blocked link also uses a lower Rician $K$ factor. For range $r$, mean received signal power $P$, and carrier wavenumber $k$, a phase-receiver snapshot is

$$
h = \sqrt{\frac{P}{K + 1}} \left(\sqrt{K}\,e^{-ikr} + Z\right) + N,
\qquad Z \sim \mathcal{CN}(0,1),\quad N \sim \mathcal{CN}(0,\sigma_{\mathrm{rx}}^2).
$$

The RSSI frontend averages Rician pilot powers in linear units before adding Gaussian readout error in dB. Its estimator and CRB use a Gaussian approximation from the first two moments of pilot power. The phase frontend incorporates receiver noise into $K_{\mathrm{eff}} = K/[1+(K+1)\sigma_{\mathrm{rx}}^2/P]$. Its visibility is the first circular moment of the Rician phasor.

$$
v_{\mathrm{RF}}
 = \frac{\sqrt{\pi K_{\mathrm{eff}}}}{2}e^{-K_{\mathrm{eff}}/2}
 \left[I_0(K_{\mathrm{eff}}/2) + I_1(K_{\mathrm{eff}}/2)\right].
$$

The probe encodes carrier phase, dual-tone beat phase, and Larmor phase relative to the background field. Signed Gaussian anomalies define the field along the sensor axis. The Larmor phase is $2\pi\gamma T(B-B_0)$, where $\gamma$ is in Hz/µT and $T$ is the interrogation time. The product probe uses three separate qubits. The Bell probe combines carrier and Larmor phases in a two-qubit block and retains a separate beat qubit, keeping the same qubit count per preparation.

Each block has logical states $\lvert 0\ldots0\rangle$ and $\lvert 1\ldots1\rangle$ with off-diagonal coherence $v e^{-i\phi}/2$. Independent phase noise multiplies the corresponding visibilities. The beat visibility is the product of the two tone visibilities, and the Bell block includes the modeled gate contrast.

## Information and placement

For spatial phase $\phi$ and visibility $v$, the block QFIM in position coordinates is

$$
J_Q = v^2 \nabla\phi\,\nabla\phi^\mathsf{T}
      + \frac{\nabla v\,\nabla v^\mathsf{T}}{1-v^2}.
$$

The solver sums information across independent blocks, beacons and preparations. Tests cross-check the expression against a symmetric logarithmic derivative (SLD) eigensolver on the density matrices. The classical probe comparator uses the same preparations and fixed equatorial measurements with binomial plus counts and $p_+ = [1 + v\cos(\phi-\theta)]/2$. On full-rank cells the corresponding inverse matrices obey $\mathrm{QCRB} \preceq \mathrm{CRB}_{\mathrm{readout}}$. The independent RSSI CRB uses the Gaussian working model and its own observation budget. [Braunstein and Caves (1994)](https://doi.org/10.1103/PhysRevLett.72.3439)

D-optimal placement maximizes the mean log determinant of the floorplan QFIM. A-optimal placement minimizes the mean trace of its inverse. The search enumerates small layout sets. For larger sets it uses greedy additions and one-beacon exchanges from both uniform and greedy starts. A diagonal ridge stabilizes the search. The reported bounds use the unregularized matrices and treat singular coordinates as unidentifiable.

The baseline selects evenly spaced perimeter candidates starting at the lower-left inset corner. The objective weights each free cell equally. The information matrices use derivatives within each wall-visibility region. The bound plots report $\sqrt{\operatorname{tr}(\mathrm{CRB})}$ for a single frame under the locally unbiased estimation assumption.

## Tracking

Weighted trilateration initializes each frame from a grid of predicted RSSI and refines a range fit with mapped wall loss. The EKF uses the same RSSI with a constant-velocity state, local RSSI Jacobians, and clipped innovations across wall transitions.

The phase filter uses RSSI and beat counts for a coarse initial search, then evaluates the full wrapped binomial likelihood on a finer grid. The particle filter applies the motion model and tempered likelihood updates. An inverse precision built from the motion prior and local QFIM scales symmetric Metropolis moves. Acceptance uses the transition density and measured likelihood. Within each layout all three trackers share the RSSI frames, and the phase filter also receives the simulated probe counts. [Arulampalam et al. (2002)](https://doi.org/10.1109/78.978374)

The reference experiment assumes calibrated beacon phases, a known magnetic map, independent diffuse snapshots, and a coherent component at the geometric phase on blocked links. Its results describe this synthetic model and the specified measurement budgets.

<!-- benchmark:start -->

## Reference benchmark

The reference run used seed `1729` and 200 steps sampled at 0.10 s intervals. The `bell` probe used 24 preparations per readout axis and beacon. The `logdet` criterion used exhaustive search over 10,626 layouts. Each layout used 4 of 24 candidates and was scored over 422 free cells at a target spacing of 0.5 m.

| Layout | Candidate indices | Mean log det QFIM | Mean QCRB trace (cm²) | Median QCRB RMS (cm) | Median readout CRB RMS (cm) | Median RSSI CRB RMS (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0, 6, 12, 18 | 23.812 | 0.145 | 0.380 | 0.486 | 0.835 |
| QFI-optimized | 5, 11, 17, 23 | 23.930 | 0.137 | 0.363 | 0.459 | 0.678 |

| Layout | Estimator | Position RMSE (m) | Median error (m) | 95th percentile error (m) |
| --- | --- | ---: | ---: | ---: |
| Uniform | RSSI trilateration | 0.6422 | 0.4088 | 1.2127 |
| Uniform | RSSI EKF | 0.6718 | 0.3967 | 1.5727 |
| Uniform | Phase Bayes | 0.0055 | 0.0041 | 0.0088 |
| QFI-optimized | RSSI trilateration | 0.5293 | 0.3792 | 0.9871 |
| QFI-optimized | RSSI EKF | 0.7344 | 0.3023 | 1.6796 |
| QFI-optimized | Phase Bayes | 0.0048 | 0.0035 | 0.0091 |

<!-- benchmark:end -->

Triangles in the floorplan plots mark beacons. Dark rectangles mark concrete partitions. Both layouts share the heatmap scale.

![Local quantum and equatorial readout bounds on the floorplan](assets/qcrb_heatmaps.png)

![Reference trajectory and estimated paths for both layouts](assets/trajectory.png)

![Empirical CDF of position error for the three estimators](assets/error_cdf.png)

## Source layout

- `environment.py` handles geometry, field maps, and Rician snapshots.
- `quantum_sensor.py` defines the logical probe states and readout.
- `fisher_bounds.py` computes quantum and classical information and bounds.
- `beacon_optimizer.py` selects discrete beacon sites.
- `estimators.py` contains the three localization estimators.
- `benchmark.py` defines the reference experiment and exports results.
- `plotting.py` renders diagnostics from the saved tables.

Citation metadata is in [CITATION.cff](CITATION.cff). The code is released under the [MIT License](LICENSE).
