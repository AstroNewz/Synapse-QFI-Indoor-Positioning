# Synapse

Ishan Narayan Shukla, Department of Computer Science & Engineering, IIIT Manipur

<!-- abstract:start -->

Synapse uses quantum Fisher information to place indoor beacons and track positions with Bell or product probes under concrete-wall loss, Rician fading, and mapped geomagnetic anomalies. In the 200-frame Bell probe simulation, phase-tracking RMSE was **5.46 mm** with uniform placement and **4.82 mm** with QFI-optimized placement.

<!-- abstract:end -->

## Architecture

```mermaid
flowchart TD
    env["environment.py<br/>Wall loss, Rician links, geomagnetic field"]
    probe["quantum_sensor.py<br/>Carrier, beat and Larmor blocks"]
    info["fisher_bounds.py<br/>Per-link QFIM on free cells"]
    sites["beacon_optimizer.py<br/>Uniform and QFI-optimized sites"]
    run["benchmark.py<br/>Both layouts on the same route"]
    rssi["estimators.py<br/>Weighted trilateration and EKF"]
    phase["estimators.py<br/>Phase Bayes with local QFIM proposals"]
    saved["results/<br/>Per-cell bounds, tracks and summary"]
    figures["plotting.py<br/>Maps, trajectories and error CDFs"]
    env --> probe --> info --> sites --> run
    run -->|Rician pilot RSSI| rssi
    run -->|RSSI and equatorial plus counts| phase
    run -->|Quantum, equatorial and RSSI bounds| saved
    rssi --> saved
    phase --> saved
    saved --> figures
```

## Reference benchmark

<!-- benchmark:start -->

The run used seed `1729`, a 0.10 s sample interval, and 24 preparations per readout axis and beacon. Each layout uses 4 of 24 perimeter sites. The D-optimal search scored all 10,626 layouts on 422 free cells with a target spacing of 0.5 m.

| Placement metric | Uniform | QFI-optimized |
| --- | ---: | ---: |
| Candidate indices | `0, 6, 12, 18` | `5, 11, 17, 23` |
| Mean log det QFIM | 23.812 | 23.930 |
| Mean QCRB trace (mm²) | 14.49 | 13.75 |
| Median QCRB RMS (mm) | 3.80 | 3.63 |
| Median equatorial CRB RMS (mm) | 4.86 | 4.59 |
| Median RSSI CRB RMS (mm) | 835.40 | 677.56 |

| Tracker | Uniform RMSE (mm) | QFI RMSE (mm) | Uniform p95 (mm) | QFI p95 (mm) |
| --- | ---: | ---: | ---: | ---: |
| RSSI trilateration | 642.23 | 529.31 | 1,212.72 | 987.15 |
| RSSI EKF | 671.82 | 734.44 | 1,572.70 | 1,679.65 |
| Phase Bayes | **5.46** | **4.82** | **8.79** | **9.10** |

<!-- benchmark:end -->

The uniform layout starts at the lower-left inset site and spaces the beacons by perimeter arc length. Tracking errors are Euclidean distances to the simulated reference. [Configuration and full-precision metrics](results/summary.json) · [Tracking metrics CSV](results/summary.csv) · [Per-cell bounds](results/bounds.csv) · [Per-frame estimates](results/tracking.csv)

## Diagnostics

![Quantum and equatorial bounds for the uniform and QFI-optimized layouts](assets/qcrb_heatmaps.png)

*Fixed equatorial readout has a higher local RMS bound across the sampled floorplan. All four panels use the same scale.*

![Reference path and tracker estimates in both layouts](assets/trajectory.png)

*Phase Bayes follows the reference through the partition openings in both layouts. Triangles mark beacons.*

![Empirical position-error distributions for the three trackers](assets/error_cdf.png)

<!-- cdf:start -->

*Median phase error is 4.10 mm with uniform placement and 3.54 mm with QFI-optimized placement.*

<!-- cdf:end -->

## Quickstart

Use an active Python 3.12 virtual environment and run from the repository root.

```sh
pip install -r requirements.txt
pip install -e .
pytest -q
python scripts/run_simulation.py --seed 1729 --steps 200 --probe bell --criterion logdet
python scripts/generate_figures.py --check-readme
```

```text
$ pytest -q
..................                                                       [100%]
18 passed in 3.73s

$ python scripts/generate_figures.py --check-readme
Wrote 3 PNGs to assets
README metrics match results/summary.json
```

The figure script reads the saved CSVs and writes the diagnostics at 300 DPI. Use `--update-readme` to refresh the abstract, tables, and CDF caption from the current summary. For the product probe and A-optimal placement, write to a separate results directory.

```sh
python scripts/run_simulation.py --probe product --criterion trace --output results/product-trace
python scripts/generate_figures.py --results results/product-trace --assets assets/product-trace
```

## Channel and probes

The geometry engine sums attenuation through finite-width concrete partitions in 2D and wall prisms in 3D. Blocked links use a lower Rician $K$ factor. At range $r$ and wavenumber $k$, the phase receiver samples

$$
h = \sqrt{\frac{P}{K + 1}} \left(\sqrt{K}\,e^{-ikr} + Z\right) + N,
\qquad Z \sim \mathcal{CN}(0,1),\quad N \sim \mathcal{CN}(0,\sigma_{\mathrm{rx}}^2).
$$

Here $P$ is mean received signal power. RSSI averages pilot powers before converting to dBm and adding readout noise. Its likelihood and bound use a delta-method Gaussian approximation. For the phase readout, let $K_{\mathrm{eff}} = K/[1+(K+1)\sigma_{\mathrm{rx}}^2/P]$. The first circular moment gives the RF visibility

$$
v_{\mathrm{RF}}
 = \frac{\sqrt{\pi K_{\mathrm{eff}}}}{2}e^{-K_{\mathrm{eff}}/2}
 \left[I_0(K_{\mathrm{eff}}/2) + I_1(K_{\mathrm{eff}}/2)\right].
$$

Signed Gaussian anomalies define the field along the probe axis. The Larmor phase is $2\pi\gamma T(B-B_0)$ relative to background field $B_0$. The product probe assigns one qubit each to carrier, beat, and Larmor phase. The Bell probe combines carrier and Larmor phase on a two-qubit block and keeps a separate beat qubit. Independent phase noise multiplies visibility factors, including those of the two beat tones. The Bell model also includes gate contrast.

## Information and tracking

On logical support $\lvert 0\ldots0\rangle$, $\lvert 1\ldots1\rangle$, each block has coherence $v e^{-i\phi}/2$. Its position QFIM is

$$
J_Q = v^2 \nabla\phi\,\nabla\phi^\mathsf{T}
      + \frac{\nabla v\,\nabla v^\mathsf{T}}{1-v^2}.
$$

Information adds across independent blocks, links, and preparations. The classical probe comparator uses the same preparations and binomial plus counts at fixed equatorial axes, with $p_+ = [1 + v\cos(\phi-\theta)]/2$. The tests verify the matrix bound against this measurement and check the QFIM against the spectral symmetric logarithmic derivative formula. The plotted local RMS bound is $\sqrt{\operatorname{tr}(\mathrm{CRB})}$ for a locally unbiased estimate in one frame. [Braunstein and Caves (1994)](https://doi.org/10.1103/PhysRevLett.72.3439)

D-optimal placement maximizes mean log determinant and A-optimal placement minimizes mean inverse trace. Both weight free cells equally. The search uses a diagonal ridge, while the reported bounds use the original information matrices and assign infinite trace to singular cells.

The RSSI trackers share the same pilot data. Weighted trilateration fits ranges using mapped wall loss. The EKF propagates position and velocity, then updates with local RSSI Jacobians and clipped innovations. Phase Bayes also uses probe counts. RSSI and beat phase seed a grid search, and the particle filter uses the wrapped binomial likelihood with QFIM-scaled Metropolis proposals. [Arulampalam et al. (2002)](https://doi.org/10.1109/78.978374)

The simulation assumes calibrated beacon phases, a known magnetic map, independent diffuse snapshots, and a coherent component at the geometric phase on blocked links.

[Citation metadata](CITATION.cff) · [MIT License](LICENSE)
