# Four-experiment sensitivity projections for PR #10

[Dark photon](dp.png) · [Inelastic dark matter](idm.png) · [Accepted yield by channel](channels.png) · [EventCalc revision 72441e2](https://github.com/YehorKyselyov/EventCalc-SHiP/tree/72441e23a29a96ad32941d2f4cab73ae054870c3)

These illustrative projections use the response and lifetime integration APIs directly. The curves trace 2.302585 expected signal events with zero background and unit efficiency after cuts. Bold curves use mean yields across four independent replicas. Thin curves show individual runs. They capture sampling fluctuations only.

## Production and acceptance

The [NA62 dump](https://arxiv.org/pdf/2303.08666#page=3) contains 80 cm of copper followed by 240 cm of iron. The benchmark approximates production by copper and omits distinct shower development in iron. The scan uses the compact tungsten primary and cascade spectra and nominal production origins. Each copper experiment receives a single production multiplier of `(63.55 / 184)^0.29 = 0.7346937448`. This approximation keeps the tungsten energy and angle distributions. It does not simulate copper shower development or the air gaps in the segmented CERN dump. The [CHARM run paper, sections 1 and 2.1 and Table 1](https://cds.cern.ch/record/188458/files/198807239.pdf) describes the shared BEBC and CHARM target configurations. The exponent is a benchmark assumption. No exposure split between configurations is assumed.

| Experiment | Protons on target | Yield multiplier | Signal selection |
|---|---:|---:|---|
| SHiP | 6 × 10²⁰ | 1 | At least two visible daughters above 1 GeV reaching the aperture |
| NA62 dump | 10¹⁸ | 0.734694 | Detector ee and μμ plus the six hadron groups, 128 vertex cells and a 1 GeV/c hadron cut |
| BEBC | 2.72 × 10¹⁸ | 0.734694 | Direct lepton pairs passing selected_leptons |
| CHARM | 2.4 × 10¹⁸ | 0.734694 | Direct lepton pairs passing selected_leptons |

The scan samples restricted parent phase space and restores its integrated probability. The NA62 direct-pair sample requires at least 20 GeV of parent energy for dark photons and 115 GeV for iDM because both tracks must exceed 10 GeV/c. The hadron sample uses its own cuts. Direct samples use 8,192 draws per replica, multiplied by 16 for NA62 iDM. For NA62 iDM between 4.2 and 8 GeV each replica averages eight batches. Sparse acceptance still limits precision near the endpoint.

Dark photons use EventCalc spectral widths and isotropic direct pairs. The spectral model closes the muon channel below threshold, including at 211 MeV. Narrow charmonium windows are omitted. The unpolarized iDM model uses Δ = 0.1, α_D = 0.1 and mediator to light-state mass ratio 3. exHad provides the spectral rates and angular weights.

For SHiP and NA62, exHad generates hadronic decays and open tau channels separately from direct pairs. The iDM sampler conditions the channel distribution on hadrons during each draw. Each family receives its branching fraction once. Per replica and open family, the decay libraries contain 2,048 dark-photon or 1,024 iDM decays. Random rotations and resampling pair them with 8,192 SHiP and 16,384 NA62 parents. Shared libraries correlate the two experiments.

## Numerical arrays

Each NPZ contains separate `direct`, `hadronic` and `tau` yields indexed by mass, experiment, replica and ε². Their sum gives the plotted signal. No additional target rescaling is needed. The `br` columns are ee, μμ, hadrons and tau pairs. `ctau_unit` is the proper decay length in metres at unit mixing. `errors` records maximum four-momentum and mass-shell residuals in GeV and GeV² for the extra decay libraries. There are 93 × 321 dark-photon and 88 × 241 iDM grid points. Contours interpolate logarithmically in both axes and yield. Open curves reach a scan boundary.

## Reproduction

Use Python 3.12 with the packages in requirements.txt. Run `python plot.py` for the sensitivity contours and `python channels.py` for the channel fractions at the lower crossing of the mean accepted yield.

For a fresh scan, first build [Pythia 8.317](https://pythia.org/releases/pythia83/pythia8317.tgz) and set `PYTHIA8_DIR` to its absolute installation path with headers, C++ library and XML data. The Python wheel alone is insufficient. The exHad setup step fetches its pinned DeLiVeR input and builds its workers. Run from this folder in a fresh environment.

```sh
set -eu
here="$PWD"
work=$(mktemp -d)
git clone https://github.com/YehorKyselyov/EventCalc-SHiP.git "$work/pr"
git -C "$work/pr" checkout 72441e23a29a96ad32941d2f4cab73ae054870c3
git clone https://github.com/maksymovchynnikov/exHad.git "$work/exHad"
git -C "$work/exHad" checkout eace156f64653916d71051fa80d63d015fc521cc
(cd "$work/exHad" && python tools/setup.py --pythia8-dir "$PYTHIA8_DIR")
cd "$work/pr"
export PYTHONPATH=.:$work/exHad VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python "$here/scan.py" "$work/results" --workers 7 --count 8192 --replicas 4
python "$here/inclusive.py" "$work" 7
python "$here/plot.py" --pack "$work"
```
