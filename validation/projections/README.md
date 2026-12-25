# Dilepton projections for PR #10

Computed with [EventCalc 72441e2](https://github.com/YehorKyselyov/EventCalc-SHiP/tree/72441e23a29a96ad32941d2f4cab73ae054870c3). These benchmarks use the response and acceptance APIs directly. They do not exercise the entire scan-card workflow or reproduce historical limits.

## Reproduction

Start in this folder with Python 3.12.16 and the packages in requirements.txt. To render the stored arrays, run `python plot.py`. For a fresh scan use an empty results directory because the worker skips existing mass files.

```sh
here="$PWD"
work=$(mktemp -d)
git clone https://github.com/YehorKyselyov/EventCalc-SHiP.git "$work/pr"
git -C "$work/pr" checkout 72441e23a29a96ad32941d2f4cab73ae054870c3
git clone https://github.com/maksymovchynnikov/exHad.git "$work/exHad"
git -C "$work/exHad" checkout eace156f64653916d71051fa80d63d015fc521cc
cd "$work/pr"
export PYTHONPATH=.:$work/exHad VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python "$here/scan.py" "$work/results" --workers 8 --count 8192 --replicas 4
python "$here/plot.py" "$work/results"
```

## Reading the scans

Each NPZ stores mediator mass in GeV, epsilon2, experiments, branching fractions (ee, μμ), unit-mixing proper decay length in metres, base draw count and expected events indexed by mass, experiment, replica and epsilon2. There are 93 × 321 grid points for dark photons and 88 × 241 for iDM. Six mass files rerun with the same seeds matched the original arrays exactly.

- Use the same compact tungsten primary and cascade spectra per proton for all four setups. Production positions are fixed at each nominal origin. Sampling restricts angle and energy to an enclosing domain and weights by its integrated flux fraction. NA62 requires both leptons above 10 GeV/c. The iDM pair carries at most 1 − (1/1.1)² of the parent energy, allowing a conservative 115 GeV parent cut. NA62 iDM uses 16 times the base draw count.
- For dark photons use the tabulated lifetime and branching fractions with isotropic two-body decays. For unpolarized iDM use the exHad Python spectral functions and lepton angular weights with Δ = 0.1, α_D = 0.1 and mediator to light-state mass ratio 3. Only direct electron and muon pairs contribute. Their summed branching fraction enters once. No hadronic events are generated.
- Use SHiP at_least_two_energy, NA62 detector_ee plus detector_mumu, and BEBC and CHARM selected_leptons with default response parameters. Multiply accepted decay probabilities at cτ = cτ_unit / ε² by the production weights, ε² and the displayed exposure.
- Contour the mean yield at −ln(0.1) with log interpolation in mass, ε² and yield. Thin curves show independent replicas. Sparse NA62 iDM acceptance near the high-mass endpoint makes its position uncertain. Open edges indicate scan bounds. Dark photon resonance windows are omitted.
- Assume zero background and unit efficiency after cuts. The four runs show sampling variability only. Target, production, detector and other systematic uncertainties are unquantified. These are illustrative projections for a common incident spectrum.
