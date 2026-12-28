# Elastic scattering mode

From general, build uPMR and run

```sh
make CXXFLAGS="-O1 -std=c++17"
./upmr --scatter --length 64 --interaction 1 --energy -1.8 --coupling 2.4 --potential 2.923 --radius 14 --tail 24 --sweeps 960000 --bins 32 --seed 7175 --check 5000
```

This opt-in mode builds a particular interacting spin target using the native Model operator strings, then runs the existing fixed-root append/retract worm with resolvent weights. It does not read a general thermal spec. Energies are in units of lead hopping. L is the number of physical spins. The lead couples through minus V minus g times the first spin Z at its origin. In conditional fluctuation variables the ground state is empty and the physical spin Z flips bit 0. The first term in the attractive pair interaction has strength u. See Chain in scatter.hpp and tests/scatter_ed.py for the two representations.

Each sweep is a return cycle of the Markov chain to the empty word, separately for each of three retained excited contact states. State order is {1}, {2}, {1,2} in one-based physical indexing. Every visit within a cycle counts, including rejected proposals. The prefix of a virtual word carries the product of minus the off-diagonal amplitudes divided by the arriving diagonal energies minus the scattering energy. The native Metropolis step includes its proposal ratio. A terminal contraction of K moves adds the short contributions exactly and leaves an infinite residual series sampled by the worm. K=0 gives the direct estimator. A larger K reduces variance near resonances at the cost of storing more rows. M is the radial cutoff in the evanescent leads only.

BARE gives the retained matrix E-H, SHORT the deterministic part of the self-energy, SIGMA the full unsymmetrized estimate and BATCH the individual bin estimates. RESULT returns the complex transmission amplitude, transmission and reflection probabilities, determinant and cofactor, each followed by its delete-one-bin jackknife error. The reflection amplitude equals t-1. Bias after nonlinear matching can be appreciable for noisy inputs. Compare amplitudes, several seeds, radii and contraction depths before interpreting a dip. The last line gives accepted worm counts, largest sampled word, farthest sampled label, maximum simultaneous occupancy, cache size and trace check diagnostics.

Tested parameters have 0 <= u <= 1, -2 < E <= -1.8, V <= 3, 0 <= g <= 2.5, L >= 4. Use integer sizes and a positive sweep count divisible by the bin count. The general mode outside --scatter has its original controls.

## Checks

Run from general with Python 3, NumPy and SciPy. Use a fresh directory for each scan. Existing scan logs with identical commands are reused.

```sh
python3 tests/scatter_check.py
python3 tests/scatter_switch.py
python3 tests/scatter_ed.py > physical.csv
python3 tests/scatter_scan.py logs
```

The physical test uses the operator builder in tests/ed.py and the infinite-lead matching formula. The switch check uses the same native operator rows as the worm. The optional --verify-ball K contracts a trial inverse inside K virtual steps and computes the residual including the outer shell. Use L > 2K+6 and M > K+1. With --witness FILE the test can repeat the residual arithmetic in fixed-point integers. This deterministic mode never supplies the Monte Carlo estimator with a reference answer.

## Homogeneous periodic spin target

Use --target ring for a translation-invariant interacting spin-1/2 ring with one local contact. Omit it to retain the edge mode. In the ring mode g is the off-diagonal matrix element of the probe after transforming to occupation labels. The physical contact is minus (V + 3g/4) times the identity minus (5g/4) times the local spin Pauli Z. The target has site cost 8, hopping J, attraction U per occupied bond and optional repulsion w per occupied triple, including every wraparound term. The transformation to physical spin operators is implemented independently in tests/bulk_ed.py using the physical ED builder.

The three retained excited channels are the central site, the even combination of its two neighbors and the even combination of the two adjacent pairs containing it. The virtual graph retains both sides. The column factors in B and the source-row normalization implement the even projection. In ring runs far is the maximum sampled graph distance along the physical ring from the contact. The optional --limit 2 flag removes higher occupations for the comparison bound only. The virtual positivity test is a sufficient condition, and inconclusive parameters cause a diagnostic exit.

Run inside general using Python with NumPy and SciPy. Use a fresh results directory for a new scan.

```sh
./upmr --scatter --target ring --length 64 --hop 0.75 --interaction 6.5 --coupling 2.04 --potential 4.23 --energy 0 --tail 14 --sweeps 480000 --seed 8274 --check 5000
mkdir -p results
python3 tests/bulk_ed.py > results/physical.csv
python3 tests/bulk_switch.py > results/sign2.log
python3 tests/bulk_scan.py results/logs
python3 tests/bulk_checks.py results
python3 tests/bulk_roots.py > results/folds.log
python3 tests/bulk_fold.py results
python3 tests/bulk_tangent_check.py results
```

The scripts use the native uPMR executable for scattering, including the finite graph trial solutions for the sign and continuation tests. The physical ED calculation is separate. Use the certificate script without Python optimization since it checks bounds with assertions. The scans along a reflection curve retune the gate when g changes. Their error estimates apply only along that curve.
