# pmr-scattering

Code for the paper

> Itay Hen, *Elastic scattering from interacting many-body targets in the permutation matrix representation*.

A single particle hopping on a line scatters elastically from one site of a saturated spin-1/2 XXZ ring. The code computes the on-shell transmission amplitude with all virtual excitations of the ring included, locates settings at which one chain reflects and another transmits with certainty, and encloses two mergers of such settings with interval arithmetic.

## Layout

| Path | Contents |
|---|---|
| `general/` | uPMR ([itay-hen/upmr-qmc](https://github.com/itay-hen/upmr-qmc), revision `0698955`) with the elastic-scattering mode added in `scatter.hpp`. `SCATTER.md` documents the mode and its options. |
| `general/tests/` | Exact-diagonalization references and the continuation, fold and worm-sampling checks. |
| `scripts/` | Drivers for the calculations in the paper (see below). |
| `independent/dense_check.py` | Dense exact diagonalization of small rings that shares no code with uPMR. |
| `independent/target_space.py` | The same amplitudes with the projectile integrated out exactly: the target Hamiltonian enters through the projectile's local Green function. Small rings and the 48-site ring. |
| `independent/divided_differences.py` | Tests of the divided-difference identities: three evaluations including confluent arguments, the walk series, and the real-time Dyson series of a driven system. |
| `independent/driven.py` | Periodically driven contact on small rings with dense linear algebra on the full target space: sideband amplitudes, flux conservation, and direct wave-packet integration of the time-dependent Schrödinger equation (`packet`, and `resonance` for a photon-assisted resonance). |
| `independent/walk_classes.py` | Amplitudes from walks of the magnons weighted by divided differences of the lead Green function, with no diagonalization. Walks are grouped into classes by end points and visit counts; the table of classes consists of integers and is independent of E, U and J. `table <depth> <order> <file>` builds it, `check <file>` compares with the direct solve, `figure <prefix> <files>` writes the numbers and the figure. |
| `independent/realtime.py` | Real-time return amplitude as a series over closed walks weighted by divided differences of exp(-itx), grouped into classes, against exact propagation. `realtime.py 18` takes about 13 minutes. |
| `independent/two_dim.cpp` | Square-lattice target: deterministic neighborhood sums (`ball`), plain walk sampling (`mc`) and exact neighborhood plus sampled remainder with guiding and splitting (`gmc`). Build with `g++ -O3 -std=c++17 -o two_dim two_dim.cpp -lpthread`; example `./two_dim gmc --J 1 --g 3 --U 3 --E 0.8 --inner 10 --depth 13 --cycles 4000000`. |
| `independent/many_site_contact.cpp` | Square-lattice target touched on `--m` sites at once: deterministic neighborhood sums (`ball`), exact neighborhood plus sampled remainder (`gmc`) and rigorous enclosures in integer arithmetic (`cert`, with the lower bound `--mu` verified by `many_site_gap.py`, e.g. `python3 many_site_gap.py 16 0.625 0.65` and `./many_site_contact cert --m 16 --g 0.625 --mu 0.65 --depth 6`). Build with `g++ -O3 -std=c++17 -o many_site_contact many_site_contact.cpp -lpthread`; example `./many_site_contact gmc --m 32 --g 0.53 --inner 4 --depth 5 --cycles 6000000`. |
| `independent/benchmark_methods.py` | Comparison of three methods at the fixed-target merger: neighborhood sum (`ball <depths>`), exact diagonalization of the ring with the leads eliminated (`ed <sizes>`; 14 sites needs about 10 GB and 20 minutes per chain) and propagation in time with a windowed Fourier transform (`time <T>`). |
| `independent/return_amplitude.py` | Return amplitude to t = 400 by sparse propagation and the transmission from its windowed Fourier transform (about 10 minutes). |
| `independent/driven_chain.py` | Driven contact on the 48-site ring with the projectile integrated out and the sidebands eliminated by a matrix continued fraction. Bound complexes outside the band, photon-assisted resonances, convergence, and the expansion in the drive amplitude. `chain <prefix>` writes all numbers and the figure of the driven-contact section; `small` compares with `driven.py`. |
| `reference/` | Output of the two interval certificates, for comparison. |
| `reproduce.sh` | Runs everything in order. |

## Requirements

A C++17 compiler, and Python 3 with NumPy, SciPy, mpmath and Matplotlib. Tested with Python 3.13, NumPy 2.2, SciPy 1.16, mpmath 1.3 and Matplotlib 3.10 on macOS with Apple clang.

Run Python without `-O`. The checks are assertions.

## Reproducing the results

```sh
./reproduce.sh
```

This builds `general/upmr` and writes all output to `general/fresh/`. It takes about 20 minutes on a laptop. The steps can also be run one at a time from `general/`; `reproduce.sh` lists them.

| Script | Result |
|---|---|
| `cert_e0.py`, `rows_e0.py` | Enclosure of the merger at zero incident energy, in the variables (g, V, J), with the expansion coefficients quoted in the paper. `rows_e0.py` audits the exported operator rows against the local rules of the model without solving anything. |
| `cert_fixed.py`, `rows_fixed.py` | The same for the merger at fixed target hopping J = 0.75, in the variables (g, V, E), including the energy and gate derivatives used in the bandwidth analysis. |
| `packet_fixed.py`, `figures_packet.py` | Wave-packet errors at the fixed-target merger: width scan, detuning scan, gate shift, convergence checks, and the packet figure. |
| `packet_e0.py`, `calibration_e0.py`, `check.py` | The corresponding calculations at the zero-energy merger. |
| `tests/bulk_fold.py`, `tests/bulk_tangent_check.py`, `audit.py` | Solution branches, the detuning curves, and the worm-sampled tail estimates with jackknife errors. |
| `probe.py`, `delay.py`, `fixed_curve.py`, `fixed_delay.py`, `replay.py` | Location of the fixed-target merger, the two solution branches, scattering-delay differences and the packet comparison of operating points. |
| `benchmark.py`, `pair.py` | Comparison with exact diagonalization on rings of 7 and 8 sites, and the projection onto at most two excitations. |
| `figures.py` | The fold and delay figures. |
| `convergence.py` | Convergence and cost of the method: truncation bound against depth and number of states, and the worm error against the number of orders summed exactly, with the convergence figure. |

The interval certificates do not depend on the accuracy of the native solver. They take trial vectors and operator rows exported by `upmr --witness`, rebuild the residual in integer arithmetic, and bound the omitted part of the resolvent through a gap estimate. They assume correct execution of the row audit, of Python integers and of `mpmath.iv`.

Last digits of calibrated points can change with compiler and library versions.

## Independent check

```sh
python3 independent/dense_check.py 10 fold
python3 independent/dense_check.py 12
python3 independent/target_space.py small 8
python3 independent/divided_differences.py
python3 independent/driven.py packet
python3 independent/driven.py resonance
cd independent && python3 driven_chain.py small && python3 driven_chain.py chain ../out_driven
```

These diagonalize the full ring of 10 or 12 sites and eliminate the projectile leads exactly. They reproduce the four operating points of the paper up to finite-size corrections that decrease rapidly with the ring length. The 12-site run needs a few gigabytes of memory and several minutes. The driven-contact run on the 48-site ring takes ten to twenty minutes on a multicore machine, and the `resonance` wave packet about ten minutes. The driven calculations are numerical and are not certified.

## License

MIT, see `LICENSE`.
