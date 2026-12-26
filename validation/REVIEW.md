# External sensitivity review

The candidate is [2fdedbc](https://github.com/YehorKyselyov/EventCalc-SHiP/commit/2fdedbcc8be4bae7a8c20586d36f9fa6371619cf). The reference is [upstream 96e26d5](https://github.com/maksymovchynnikov/EventCalc-SHiP/commit/96e26d5120d10ff924ba0214b459bb31b6b335c0). The validation branch adds tests, fixtures, scripts and this report. No runtime files differ.

## Scientific scope

All four responses meet **B for the stated idealized calculations**. B requires independent numerical checks, a source for the relevant geometry or cuts, and explicit assumptions. No response earns A, which would require a matched published yield or sensitivity curve. The examples use synthetic production and cannot establish experimental reach. A volume count is a denominator, not a selected yield.

| Response | Evidence and cross-check | What limits the comparison |
| --- | --- | --- |
| SHiP | The [dark-photon projection](https://arxiv.org/pdf/2409.11096#page=9) uses the 32–82 m longitudinal range. The five selections reproduce upstream. Independent checks cover the exponential integral, dipole trajectory and displaced three-body decays. | The bundled default flux is newer than the study, as explained in the [README](../README.md). The [aperture and IP model](../eventcalc/experiments/ship_cuts.md) omits tracking inefficiencies. A matched historical production and reconstruction setup is needed for the reach curve. |
| NA62 | Checked the [electron pointing ellipse and fiducial region](https://arxiv.org/pdf/2312.12055#page=2), [muon rectangle, Eq. 11](https://arxiv.org/pdf/2303.08666#page=8), and [hadron separations and pointing](https://arxiv.org/pdf/2502.04241#page=4). Independent vertex integration covers invisible daughters and hadron tracks with soft photons. | The [fiducial contour](../eventcalc/experiments/na62_cuts.md) is digitized. The common cylinder, aperture proxy and 1 GeV hadron momentum cut are approximations. The fixture pools do not supply the full published flux, trigger, veto, resolution or reconstructed mass window. |
| BEBC | [Table 1](https://arxiv.org/pdf/2208.00416#page=9) gives the dump distance and 3.57 × 2.52 × 1.85 m box. The [dark-photon recast](https://arxiv.org/pdf/2409.11096#page=7) motivates the individual energy threshold. Tests check ray intersections, independent integrated yields, transverse mass, thresholds and efficiency. | [Default cuts](../eventcalc/experiments/bebc_cuts.md) impose 1 GeV on each lepton. The HNL reanalysis uses pair energy and additional scanning and identification conditions. Its efficiency cannot be transferred without matching that analysis. |
| CHARM | The [dark-photon recast](https://arxiv.org/pdf/2409.11096#page=7) gives a 5 m offset at 480 m, 35 m length and 6.4 m detector. Checks cover off-axis entry, independent plane clipping and translated origins. | The [521.4 m plane](../eventcalc/experiments/charm_cuts.md) is a rectangular proxy. The recast uses about 1.7 × 10¹⁸ POT and a range of efficiencies. The [alternative prescription](https://arxiv.org/pdf/2405.08081#page=27) uses different exposure and efficiency. No measured efficiency map or matched off-axis flux was used. |

## Audit findings and design decisions

1. **Ordered parents biased channel assignment.** The underlying generator draws multinomial channel counts and returns channel groups. The original two-channel test had just one channel transition across 256 ordered parents. Grouped rows can associate high weights or a narrow angular region with one channel. The scan now permutes parents before boosting and restores their indices afterwards. This preserves the generator's label contract for other users. External decays use fixed blocks of 4096 so changing reader chunks from 256 to 27 reproduces the same daughters. Runtime multi-channel seeded outputs can change. The ordinary simulation launcher retains its own sampling behavior.
2. **Displaced NA62 parents lost or gained flight distance.** A parent born at 127.31 m gave 0.054860 instead of 0.133022 in the weighted volume test. Add the production coordinate as a boundary and clip hadron cells before sampling and integration. Check both the accepted intervals and cumulative cutflow, including production after the volume.
3. **Ambiguous inputs hid user mistakes.** One resolver handles the fallback to SHiP, rejects conflicting settings and records the selected efficiency. Reject duplicate sampled arrays even if recompressed. Distinct hashes cannot prove independent draws. The reader processes one replica at a time but still materializes each NPZ. Splitting the reader into chunks does not cap archive memory.
4. **Separate concerns at the narrowest useful boundary.** Share pair kinematics across NA62 and BEBC and uniform-field transport across NA62 and SHiP. Geometry remains local to each response. Keep the lifetime engine independent of detector cuts. The decay-only path reuses HNL source validation and rejects a changed width file. Replacing the full upstream generator would affect unrelated simulation workflows. The adapter still depends on its private decay method and block counter, which the replay test exercises.

5. **Runtime scans counted invisible dark matter as visible.** The scanner now shares its default invisible IDs with the decay adapter. A 3 GeV mediator test using the bundled iDM card, 4,096 draws per replica and seeds 17 and 18 reproduces the explicit invisible χ₁ result. An explicit override remains possible.
6. **Runtime production uses target-relative coordinates.** The NA62 scanner adds (0, −0.022, 23.07) m once, preserving relative displacements. Tests cover point production, synthetic correlated offsets, an already translated provider and actual replica seeds. A separate 300 MeV compact ee check with 65,536 draws per replica and seeds 17 and 18 agreed with manually translated origins to relative tolerance 10⁻¹². The published projection scripts already apply both physical conventions directly.

## Normalization and numerical checks

For one replica sum over parents and disjoint accepted intervals. Each contribution is exposure × production scale × weight × efficiency × [exp(−a/L) − exp(−b/L)]. Here a and b are forward path distances from production and L = |p| cτ / m. Prepared intervals store distances divided by the boost. Use the stable exponential difference for short intervals. The grid approximation and the hadronic midpoint approximation have separate errors.

A spectrum contributes its production probability divided by the total draws. Density conversion includes both bin widths. Parent rows already carry signed integral weights. Conditional decays multiply by the selected branching fraction once. Complete decays already contain that factor. Varying the production shape or branching fractions requires new samples. The error is the sample standard deviation across independent replicas divided by the square root of the replica count. It omits systematic uncertainties.

- The 1 GeV SHiP example matched all five columns, replica errors and threshold intervals. Provider, NPZ, single-channel runtime and HNL reference arrays matched upstream. The 1 GeV HNL check uses mixing (0.3, 0.4, 0.3). Its lifetime function returned 0.0007127326524984867 in upstream units.
- A 0.3 GeV dark photon with 256 native parents, seed 17 and unit production normalization reproduced the external decay path within relative tolerance 10⁻¹². The weight difference was about 10⁻¹⁵ relative. Changing detector response preserved the input daughters.
- The default 8192-node result peaked at 685.781501 events versus 685.776034 exactly integrated. The maximum absolute difference divided by the exact peak was 7.97 × 10⁻⁶. For signed cancellations compare absolute errors. Tests also exercise disjoint threshold regions and zero support.
- Moving from 128 to 256 vertex cells changed the six NA62 hadronic arrays by 0.069%, 0.064%, 0.189%, 0.076%, 0.167% and 0.244% at 0.30, 0.50, 0.78, 0.90, 1.01946 and 1.10 GeV. Each number is the largest absolute change divided by that fixture's 256-cell peak. These are observations on 96-parent subsets, not universal error bounds.
- Paired examples gave identical grids within relative tolerance 10⁻¹² and absolute tolerance 10⁻¹⁸. Peak entries were 7.34982, 8.86008, 0.0816062 and 0.103014 for SHiP, NA62, BEBC and CHARM. These include volume columns.
- A local macOS arm64 run took about 26 ms for the warm provider scan on both revisions. Process peak resident memory through the runtime scan was about 562 MiB upstream and 499 MiB on the candidate. JIT compilation and cache state affect these observations.
- All 64 tests passed with a built exHad checkout. The suite uses Python 3.12.16 and Pythia 8.317.1. The external examples disable exHad. Full correlated production and historical detector simulations remain untested.

## Reproduce from the validation commit

Run in a clean validation checkout on macOS. The helper uses the Unix resource module. The published candidate and upstream commits must be available locally. Use a new output directory for each run. For all 64 tests, build exHad as described in the [projection instructions](projections/README.md) and export EXHAD_ROOT pointing to that checkout. Without it the iDM integration test is skipped.

```sh
set -eu
root="$PWD"
d=$(mktemp -d)
uv venv --python 3.12 "$d/env"
py="$d/env/bin/python"
uv pip install --python "$py" -r validation/requirements-macos.txt
git worktree add --detach "$d/base" 96e26d5120d10ff924ba0214b459bb31b6b335c0
git worktree add --detach "$d/public" 2fdedbcc8be4bae7a8c20586d36f9fa6371619cf
"$py" -m unittest discover -s tests -v
(cd "$d/base" && PYTHONPATH=. "$py" "$root/validation/baseline.py" "$d/before")
(cd "$d/public" && PYTHONPATH=. "$py" "$root/validation/baseline.py" "$d/after")
(cd "$d/public" && "$py" -m examples.external_inputs --output "$d/examples")
"$py" validation/compare.py "$d/before" "$d/after" "$d/examples"
git worktree remove "$d/base"
git worktree remove "$d/public"
```

The scripts print input hashes, timings and discrepancies. The fixed regression tolerances live beside each assertion. If the proposed code changes, rerun on its new revision and update the validation link.
