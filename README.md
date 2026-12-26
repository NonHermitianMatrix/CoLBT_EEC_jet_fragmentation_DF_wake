# Energy-energy correlators of jets in heavy-ion collisions

This repository holds the analysis code for the paper (please cite it when using these codes' methods):

> **Probing jet-medium interactions in heavy-ion collisions using energy-energy correlators**
> Rushil Saraswat\*, Aditya Prasad Dash\*, Huan Zhong Huang, Gang Wang, Xin-Nian Wang, Zhong Yang
> Physical Review C (2026), DOI: [10.1103/rwj8-dbkm](https://doi.org/10.1103/rwj8-dbkm)
>
> \* These authors contributed equally to this work.

## What the code does

An energy-energy correlator (EEC) shows how the energy inside a jet is shared between pairs of hadrons, as a function of the angular distance ΔR between them.

The code reads simulated photon-jet (γ-jet) events and calculates the EEC of the charged hadrons in each jet. It compares two kinds of collisions at 5.02 TeV:

- **Pb+Pb** (0–10% most central), simulated with the CoLBT-hydro model. The jet passes through hot quark-gluon plasma.
- **p+p**, where there is no plasma. This is the reference.

In Pb+Pb, the jet cone also contains many soft hadrons that do not come from the jet. The code removes them using "mixed events", which are other Pb+Pb events with a similar number of particles.

## Files

| File | What it does | Paper figure |
|---|---|---|
| `m12mixed_etabase_creation.py` | Finds three mixed events (`m1`, `m2`, `mixed`) for each γ-jet event. **Run this first.** | Used by all |
| `EEC_gamma_match.py` | EEC with the standard background subtraction. p+p and Pb+Pb events are matched by photon pT. | 1, 2 and 4(a),(b) |
| `EEC_augmented_gamma_match.py` | EEC with the data-augmented background subtraction, which corrects for the wake of the jet. | 3 |
| `EEC_pbjet_ppgamma_match.py` | The p+p photon pT is matched to the Pb+Pb jet pT. | 4(c),(d) |
| `EEC_leading_had_match.py` | Events are matched by the pT of the leading charged hadron in the jet. | 4(e),(f) |
| `const.py` | Grids and integration weights for the soft-hadron data. | Used by all |
| `spec_new.py` | Tools for soft-hadron spectra and flow. | Used by all |

The model-augmented curve in Fig. 2 and the plotting macros are not included.

## Event selection

| Quantity | Cut |
|---|---|
| Photon pT | > 100 GeV/c |
| Photon pseudorapidity | \|η\| < 1.44 |
| Jet pT | > 50 GeV/c |
| Jet pseudorapidity | \|η\| < 1.6 |
| Angle between jet and photon | \|Δφ\| > 2π/3 |
| Jet radius | 0.5 |
| Charged hadron pT | > 20 MeV/c |
| Jet pT / photon pT (Fig. 4 only, Pb+Pb) | ≤ 1.2 |
| p+p and Pb+Pb matching | within 5% |
| Mixed-event multiplicity matching | within 0.1%, counted at \|η − η_jet\| > 0.5 |

## What you need

- Python 3
- [ROOT](https://root.cern) with Python support (PyROOT)
- NumPy, pandas and SciPy

```bash
pip install numpy pandas scipy
```

To check that everything is installed:

```bash
python3 -c "import ROOT, numpy, pandas, scipy; print('OK')"
```

## Input data

The simulated events are not part of this repository. Please contact the authors of the paper to ask for them.

The scripts expect one folder per event:

```
/home/CoLBT/event0/   Pb+Pb events
/home/CoLBT/event1/
...
/home/PP/event0/      p+p events
/home/PP/event1/
...
```

These files are read. All momenta are in GeV.

| File | Content | Columns |
|---|---|---|
| `gamma.dat` | The photon | px, py, pz, E |
| `hadjet.dat` | The jet | number, px, py, pz, E, η |
| `NewConRecom.dat` (Pb+Pb) | Hadrons from hard partons | pid, px, py, pz, E, mass, x, y, z, t |
| `dNdEtaPtdPtdPhi_Charged.dat` (Pb+Pb) | Soft charged hadrons from the hydro simulation | A grid in η, pT and φ (see `const.py`) |
| `hadron.dat` (p+p) | All hadrons | pid, px, py, pz, E |

## Set the paths

The folder paths are written inside the scripts. If your folders are different, change them before you run:

- **Input and output folders:** at the bottom of each script.
- **Mixed-event folder:** `output_base_path` in `m12mixed_etabase_creation.py`. Use the same folder for `MB_DATAPATH` (near the top of `EEC_gamma_match.py` and `EEC_augmented_gamma_match.py`) and for `mb_datapath` (at the bottom of the other two EEC scripts).
- **Number of events:** `start_file`, `end_file`, `pp_start` and `pp_end`, at the bottom of each script. The end number itself is not included.

## How to run

Keep all the Python files in the same folder and run the commands from there.

**Step 1.** Make the mixed events. Wait for this to finish before you go on. It copies files, so it needs about 2.5 MB of disk space for each matched event.

```bash
python3 m12mixed_etabase_creation.py
```

**Step 2.** Run the EEC scripts. The order does not matter.

```bash
python3 EEC_gamma_match.py
python3 EEC_augmented_gamma_match.py
python3 EEC_pbjet_ppgamma_match.py
python3 EEC_leading_had_match.py
```

With thousands of events, each script can take hours.

## Output

| Output file | Made by | Paper figure |
|---|---|---|
| `EEC_embed_expt_Regional.root` | `EEC_gamma_match.py` | 1 and 2 |
| `EEC_embed_expt_Regional_Fig4ab.root` | `EEC_gamma_match.py` | 4(a),(b) |
| `EEC_embed_augmented_expt_Regionalt_etac.root` | `EEC_augmented_gamma_match.py` | 3 |
| `EEC_embed_parton_match_exptjpt.root` | `EEC_pbjet_ppgamma_match.py` | 4(c),(d) |
| `EEC_embed_parton_match_expt.root` | `EEC_leading_had_match.py` | 4(e),(f) |

Each file has the folders `PbPb`, `PP` and `JetCounts`. The main histograms are:

| Folder | Meaning |
|---|---|
| `PbPb/newcon_cone` | EEC of the jet shower hadrons in Pb+Pb |
| `PP/hadron_cone` | EEC of the jet hadrons in p+p |
| `signal` | Pairs of hadrons from the same event (S × S) |
| `sm1` | Pairs between the event and mixed event 1 (S × M1) |
| `m1m1` | Pairs inside mixed event 1 (M1 × M1) |
| `m1m2` | Pairs between mixed events 1 and 2 (M1 × M2) |
| `JetCounts` | Number of jets |

`EEC_embed_expt_Regional_Fig4ab.root` has only `newcon_cone`, `hadron_cone` and `JetCounts`.

To get the EEC after background subtraction, combine the histograms like this:

```
EEC = signal - sm1 - m1m1 + m1m2
```

The histograms are not normalized. Divide them by the number of jets and by the bin width before plotting.

In the histogram names, `n1` means that the energy weight has power 1, which is the one used in the paper. `pch0.0` means that there is no hadron pT cut beyond the 20 MeV/c above, and `pch1.0` means pT of at least 1 GeV/c.

## Credits

`const.py` was written by lgpang (see the top of the file).

If you use this code, please cite the paper above.
