# Boötes III is a Tidally Disrupting Ultra-Faint Dwarf Galaxy on an Eccentric Polar Orbit

This repository contains the code, intermediate data, and figures for
**Li et al. (2026), "Boötes III is a Tidally Disrupting Ultra-Faint Dwarf Galaxy on an Eccentric Polar Orbit"**.
It includes only the analysis pipeline and figures, not the paper text; the paper is to appear in *The Open Journal of Astrophysics* (OJAp).

## Layout

```
boo3/
├── data/             ← input catalogues + small derived stamps used by the notebooks
├── notebooks/        ← analysis notebooks + heavy-compute Python scripts
├── output/           ← intermediate products (regenerable; LOCAL-ONLY, git-ignored except the 2 machine-readable tables)
└── figures/          ← final paper figures (PDF)
```

## Key data products released here

Three data products are distributed in this repository so that the membership
analysis can be inspected and reproduced without access to the non-public
S$^5$ DR2 raw catalogue — two are pipeline outputs (the 21-member and
5-RR-Lyrae machine-readable tables) and one is the input stamp the GMM is fit
to (the 120-star catalog):

| File | Contents |
|---|---|
| **`output/boo3_21mem_machine_readable.csv`** | The 21 high-probability Boötes III RGB members from the GMM fit ($P_{\rm mem} > 0.95$) — the same stars listed in Table 3 of the paper. Columns: Gaia DR3 `source_id`, sky position (`ra`, `dec`, plus tangent-plane offsets from the new centroid), dereddened Legacy Survey DR9 $g_0, r_0$, $S^5$ heliocentric line-of-sight velocity and error, $S^5$ [Fe/H] and error, Gaia DR3 proper motions and errors with the correlation coefficient, $S^5$ S/N and the GMM-input quality flag, and the median GMM membership probability with its 16/84-percentile interval. This is the machine-readable companion table. |
| **`output/boo3_5rrl_machine_readable.csv`** | The five Boötes III RR Lyrae stars used in the distance derivation (Table 4 of the paper): three identified by cross-matching the $S^5$ DR2 footprint with the Gaia DR3 RR Lyrae catalogue, plus one match each from the Keck/DEIMOS catalogue of Geha+2026 and the MMT/Hectospec catalogue of Carlin+2018. The `source_catalog` column flags the provenance (`S5` / `Geha2026` / `Carlin2018`); $S^5$-specific columns (`decam_g0`, `decam_r0`, `vel_calib`, `vel_calib_std`, `best_sn_1700d`) are left blank for the two literature-only RRLs. Includes Gaia DR3 PMs, intensity-averaged $G$, RRL type and period, plus the per-star $A_G$, distance modulus, and heliocentric distance adopted in this work. |
| **`data/boo3_input_120.csv`** | The 120-star input catalog to which the Gaussian mixture model is fit — the small post-cut "stamp" of $S^5$ DR2 around Boötes III that survives our quality + ellipse + PM-box cuts. Although $S^5$ DR2 itself is not yet public (release expected summer 2026, T. S. Li et al., in preparation), distributing this stamp lets anyone re-run the GMM and reproduce the 21-member list using only the public code in this repository. |

To reproduce the membership analysis end-to-end:

```sh
python notebooks/01_compute_gmm.py
```

The script automatically loads `data/boo3_input_120.csv` if it is present and
skips the (S$^5$-DR2-dependent) build-from-scratch step.  The 21-member list
written to `output/boo3_21mem_machine_readable.csv` is then produced by the
companion notebook `notebooks/01_members_gmm_orbits.ipynb`, alongside
the LaTeX Table 3 in the paper.

## Citing this work

```bibtex
@ARTICLE{Li2026BooIII,
  author  = {{Li}, Ting S. and {S$^5$ Collaboration}},
  title   = "{Bo{\"o}tes III is a Tidally Disrupting Ultra-Faint Dwarf Galaxy on an Eccentric Polar Orbit}",
  journal = {The Open Journal of Astrophysics},
  year    = 2026,
  eprint  = {2607.07803},
  archivePrefix = {arXiv},
  note    = {accepted}
}
```

## Reproducing the analysis

Each notebook is self-contained — all paths, constants, and modelling code live
inline so reading top-to-bottom gives the complete workflow. Top-level scripts
(`01_compute_gmm.py`, `01_compute_orbits.py`, `02_compute_spray.py`) handle the
heavy compute; the notebooks read their outputs and produce the paper figures.

The analysis uses standard scientific-Python packages: `numpy`, `scipy`,
`pandas`, `astropy`, `matplotlib`, `galpy` (orbits, actions, particle spray),
`emcee` (GMM sampling), `corner`, `h5py`, `multiprocess`, `PyMuPDF` (`fitz`), `Pillow`, and `adjustText`.

The published figures/tables were produced in a conda environment with
Python 3.12.13, `numpy` 2.4.3, `scipy` 1.17.1, `astropy` 7.2.0, `galpy`
1.12.0.dev0 (a development build from the project's `main` branch), `emcee` 3.1.6, `matplotlib` 3.10.8,
`pandas` 3.0.2, `h5py` 3.16.0, and `corner` 2.2.3. Small pixel-level figure
differences are expected with other versions.

```sh
# Run from the repository root.
python notebooks/01_compute_gmm.py
python notebooks/01_compute_orbits.py
python notebooks/02_compute_spray.py all   # ~2–3 h
jupyter nbconvert --to notebook --execute --inplace notebooks/01_members_gmm_orbits.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_streamtrack_fig5.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_velocity_gradient_fig7_8.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_action_peri_sgr_fig9_10_11.ipynb
```

### What each script / notebook produces

| Script / notebook | Produces |
|---|---|
| `01_compute_gmm.py` | Gaussian-mixture membership fit → posterior chains in `output/` (reads `data/boo3_input_120.csv`) |
| `01_compute_orbits.py` | Orbit integrations / per-component trajectories in `output/` |
| `02_compute_spray.py` | `galpy` particle-spray tidal-stream caches in `output/` (~2–3 h) |
| `00_check_sim_centers.py` | Diagnostic check of the N-body snapshot centering |
| `01b_build_rrl_csv.py` | **`output/boo3_5rrl_machine_readable.csv`** — the 5 RR Lyrae (Table 4), built from the committed RRL stamp |
| `01_members_gmm_orbits.ipynb` | Figs 1, 2, 3, 4 and appendix Figs `figA1`–`figA4`; the LaTeX bodies of Tables 3, 4, A1, B1; and **`output/boo3_21mem_machine_readable.csv`** (the 21 members, Table 3) |
| `02_streamtrack_fig5.ipynb` | Fig 5 (stream-track grid) |
| `03_velocity_gradient_fig7_8.ipynb` | Figs 7 and 8 (velocity-gradient comparison; φ₁ stream diagnostic) |
| `04_action_peri_sgr_fig9_10_11.ipynb` | Figs 9, 10, 11 (action / integrals-of-motion vs. dwarfs; vs. streams; Boo III mock stream vs. Sgr) |

The two **machine-readable tables** in `output/` (the 21 members and the 5 RR
Lyrae) are the data products a reader is most likely to want directly — see
[Key data products](#key-data-products-released-here) above for their full
column descriptions. Inputs that are not public (the $S^5$ DR2 catalog) or too
large to host here are described under [External input files](#external-input-files-the-only-files-not-in-this-repo);
please contact the authors if you need them.

## External input files (the only files NOT in this repo)

This repository is **self-contained and runnable locally**: every intermediate
product in `output/` is generated by the scripts in `notebooks/`. The pipeline
consumes **four** external inputs that live outside the repository (three large simulation/catalog files, plus one proprietary S⁵ product).
Locally they are symlinked into `data/` (so the pipeline just runs); they are
git-ignored and never uploaded. To run the pipeline, place these files
(or symlinks to them) in `data/`:

| File (in `data/`) | ~Size | Used for | Where to obtain |
|---|---|---|---|
| `cat_s5_public_dr2.0_beta0.fits` | large | S⁵ DR2 spectroscopic catalog: full-field background in Figs 1 & B1, and the GMM input build | S⁵ DR2 release (T. S. Li et al., in prep., expected summer 2026). A 120-star stamp (`data/boo3_input_120.csv`, committed) lets the GMM be re-run **without** this file. |
| `boo3_v3_1e6.0Msun_McMillan.h5` | ~96 MB | Restricted N-body snapshot for the velocity-gradient comparison (§6.2) and `00_check_sim_centers.py` | Zenodo: <https://doi.org/10.5281/zenodo.25097135>. |
| `boo3_v3_1e6.0Msun_galpy.h5` | ~96 MB | Same 1e6 Msun N-body run integrated in MWPotential2014 -- the second (green) band in Fig 8 (`03_velocity_gradient_fig7_8.ipynb`) | Zenodo: <https://doi.org/10.5281/zenodo.25097135>. |
| `all_streams_DR3_v7_snr5_McMillan17Best.fits` | ~2.6 MB | S⁵ stellar-stream catalog (Li et al. 2022) for the Fig 10 stream comparison (`04_action_peri_sgr_fig9_10_11.ipynb`) | Proprietary until the S⁵ DR2 release (T. S. Li et al., in prep.); contact the authors. |

(The Sgr stream catalog of Vasiliev & Belokurov 2021, `data/vasiliev2021_sgr_catalog.dat`,
~7.7 MB, used in Figs 9–11, **is** committed directly — it is small, public Zenodo data.)

A further large external catalog — the full Gaia DR3 RR Lyrae catalog
(Clementini et al. 2023; `gaiadr3_RRLyrae_FullClementini.csv`, ~845 MB) — is the
*provenance source* for the committed 5° stamp `data/gaiadr3_RRLyrae_boo3_5deg.csv`,
but **no script in this repository reads it directly**: the pipeline runs entirely
off the small committed stamp. The stamp was cut from the full catalog in a
pre-repo step that is not part of the committed pipeline; the full catalog is kept
locally (outside the repo) and can be re-obtained from the Gaia DR3 `vari_rrlyrae`
table if the stamp ever needs to be rebuilt.

All other `data/` files (the small post-cut "stamp" catalogs, including the RRL
stamp) **are** committed.

## What is committed vs. local-only

- **Committed / uploaded:** all code (`notebooks/`), the small input stamps in
  `data/`, the two machine-readable table products + `README.md` in `output/`,
  this top-level `README.md`, and `figures/`.
- **Local-only (git-ignored, fully re-derivable):** the four external
  inputs above (and the full RRL provenance catalog, which lives outside the repo
  entirely), and everything else in `output/` (GMM chains, orbit/spray/action
  caches, N-body-derived products). These are produced by running the scripts in
  `notebooks/` and are kept locally so the repo is runnable end-to-end, but are
  not uploaded. Regenerate them with the recipe above. The N-body snapshots
  are archived on Zenodo at <https://doi.org/10.5281/zenodo.25097135>.

## Compute provenance

The analysis pipeline and public-release structure were prepared with the help
of Anthropic's **Claude Code** (Claude Opus 4.8) as an interactive coding
assistant — for organising the analysis into the documented notebook + script
structure delivered here, regenerating auto-generated tables from the
notebooks, and running internal-consistency audits on the manuscript.  All
scientific results, design decisions, and conclusions are the responsibility of
the authors.

## License

Code under the MIT License (see `LICENSE`).  Paper text under CC BY 4.0.
