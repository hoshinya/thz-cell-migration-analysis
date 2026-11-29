# Analysis code for "Terahertz radiation reversibly slows collective cell migration and remodels the actin cytoskeleton"

Hiromichi Hoshina and Masahiko Harata

This repository contains the custom Python code used in the above study for
(1) tracking all nuclei in time-lapse images of a wound-healing assay and
(2) quantifying F-actin intensity, front/rear distribution, and fiber orientation in fixed cells.

The image data are available from SSBD:repository: [DOI to be added].

## Contents

| Folder | Purpose | Figures |
|---|---|---|
| `nucleus_tracking/analysis_drift_corrected/` | Step 1. CLAHE, Cellpose-SAM segmentation, phase-correlation stage-drift correction, tracking (Hungarian algorithm), per-cell metrics (`pipeline.py`, `drift_correction.py`, `run_all.py`) | Figs. 1–3 |
| `nucleus_tracking/analysis_drift_corrected4/` | Step 2. Residual correction of coherent frame-to-frame shifts caused by autofocus (`residual_drift_correction.py`, `residual_reanalyze.py`) | Figs. 1–3 |
| `nucleus_tracking/analysis_drift_corrected2/` | Step 3. Analysis restricted to nuclei within 0.8 mm of the image center, and speed time courses (`roi_reanalyze.py`, `speed_timecourse_percentile.py`) | Figs. 1–3 |
| `nucleus_tracking/analysis_drift_corrected3/` | Control analysis without drift correction | – |
| `fixed_cell_analysis/comparison_4exp_jasp/scripts/` | Cellpose-SAM segmentation of fixed cells (`wh_cellpose.py`), per-cell F-actin intensity and front/rear ratio (`wh_polarity.py`, `wh_merge_norm_4exp.py`, `wh_merge_fr_4exp.py`), intensity profile from the free edge (`wh_edgeprofile.py`) | Figs. 4, 5 |
| `fixed_cell_analysis/cell_picker/` | Interactive tool for selecting correctly segmented cells (`wh_cell_picker.py`) | Figs. 4–6 |
| `fixed_cell_analysis/comparison_4exp_jasp_selected/` | Statistics with the cell sheet as the unit of replication (`wh_sheettests.py`) and supplementary analyses | Figs. 4–6 |
| `fixed_cell_analysis/comparison_4exp_jasp_selected/orientation_bank/scripts/` | Fiber-orientation analysis with an oriented line-filter bank (`wh_orient_bank.py`, `wh_orient_bank_run.py`) | Fig. 6 |

Folder names are those used during the study and have been kept so that the scripts run unchanged.
Some scripts in these folders were used for exploratory analyses that are not reported in the paper.

## Requirements

Python 3.10. See `requirements.txt`. Nuclei and cells were segmented with Cellpose 4.1.1 (Cellpose-SAM)
running on PyTorch 2.11 (CUDA 12.8) with an NVIDIA RTX 3060 GPU; the code also runs on a CPU.

```
pip install -r requirements.txt
```

## Usage

### Nucleus tracking (live-cell imaging)

1. Place each time-lapse dataset (one folder of frames per experiment) under `analysis_drift_corrected/Data/`.
2. `python analysis_drift_corrected/scripts/run_all.py` (segmentation, drift correction, tracking)
3. `python analysis_drift_corrected4/scripts/residual_reanalyze.py` (residual autofocus-shift correction)
4. `python analysis_drift_corrected2/scripts/roi_reanalyze.py` (analysis within 0.8 mm of the center)
5. `python analysis_drift_corrected2/scripts/speed_timecourse_percentile.py` (speed time courses)

### Fixed-cell analysis

1. `python wh_cellpose.py <experiment folder>` (segmentation of whole cells and nuclei)
2. `python wh_cell_picker.py` (selection of correctly segmented cells)
3. Per-cell quantification and merging of experiments (`wh_merge_norm_4exp.py`, `wh_merge_fr_4exp.py`)
4. Fiber orientation (`orientation_bank/scripts/wh_orient_bank_run.py`)
5. Statistics (`wh_sheettests.py`)

Several scripts contain absolute paths to the original data folders (`D:/Documents/...`) near the top of the file.
Edit these paths to match the location of the downloaded data before running.

## Note

A large language model (Claude, Anthropic) was used to assist with writing this code.
The authors reviewed and verified the code.

## License

MIT License (see `LICENSE`).

## Citation

Hoshina, H. & Harata, M. Terahertz radiation reversibly slows collective cell migration and remodels the actin cytoskeleton. [journal, year, DOI to be added].

## Contact

Hiromichi Hoshina, RIKEN Center for Advanced Photonics (hoshina@riken.jp)
