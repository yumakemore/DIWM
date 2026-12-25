# DIWM: Dual-Interaction Wave Mechanics

**Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems**

[![arXiv](https://img.shields.io/badge/arXiv-2612.40287-b31b1b.svg)](https://arxiv.org/abs/2612.40287)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25557870.svg)](https://doi.org/10.5281/zenodo.25557870)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official manuscript source, TikZ architectural diagrams, and reproducible 5-seed PyTorch diagnostic benchmarks for **Dual-Interaction Wave Dynamics (DIWD)**.

## Overview

Modern sequence modeling and open quantum dynamics share a fundamental structural divide between **delocalized coherent superposition** and **localized state consolidation**:

1. **Internal Interference (`PadongInterference`):** When a single particle wave (an input sequence) encounters a structural potential and splits into phase-coherent sub-waves (token elements), unitary superposition ($\hat{H}_0$) redistributes Born probability density ($|\Psi|^2$) across latent coordinates without inducing state collapse.
2. **External Integration (`DAWINLinear`):** When a forming particle wave converges with an external incoming wave packet across continuous time $\Delta t$, non-Hermitian dissipative coupling ($\hat{H}_{\mathrm{eff}} = \hat{H}_0 - i\hat{\Gamma}$) drives damped coalescence into a localized pointer state.

This repository provides:
* Complete LaTeX manuscript (`main.tex`) including spectral stability proofs and the exact Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) correspondence.
* Modular TikZ diagram (`fig_dual_interaction_tikz.tex`) illustrating the coupled dual-interaction signal flow.
* Reproducible 5-seed PyTorch diagnostic benchmark suite (`stage5_coupled_lattice.py`) evaluating non-Hermitian lattice integration against fixed-step RK4 alongside internal-interference and external-integration ablations.

## Repository Structure

```text
.
├── main.tex                       # Full LaTeX manuscript (Overleaf-ready entry point)
├── arxiv.sty                      # Single-column arXiv preprint style file
├── fig_dual_interaction_tikz.tex  # Modular TikZ diagram (Regime I & Regime II)
├── stage5_coupled_lattice.py          # 5-seed Physics & AI diagnostic benchmark suite
├── stage3_results_table.tex       # Exported 5-seed diagnostic LaTeX table
├── fig_stage3_diagnostics.pdf     # Exported 3-panel diagnostic vector figure
├── fig_stage3_diagnostics.png     # Exported 3-panel diagnostic raster preview
├── CITATION.cff                   # Citation metadata
├── .zenodo.json                   # Automated Zenodo DOI archival metadata
├── LICENSE                        # MIT License
└── .gitignore                     # LaTeX and Python build exclusions
```

## Quickstart

### 1. Run Diagnostic Benchmarks
Install the required Python packages and run the 5-seed diagnostic suite:

```bash
pip install torch numpy matplotlib
python3 stage5_coupled_lattice.py
```

Running `stage5_coupled_lattice.py` reproduces the empirical results and automatically exports:
* `stage3_results_table.tex` — Publication-ready LaTeX `booktabs` table.
* `fig_stage3_diagnostics.pdf` & `fig_stage3_diagnostics.png` — 3-panel convergence and lattice error figure.

### 2. Compile the Manuscript (Overleaf or Local)
Upload `main.tex`, `arxiv.sty`, `fig_dual_interaction_tikz.tex`, `stage3_results_table.tex`, and `fig_stage3_diagnostics.pdf` to Overleaf (with `main.tex` set as the Main document), or compile locally:

```bash
pdflatex main.tex
pdflatex main.tex
```

## Related Projects & Foundations

* **DAWIN (Damped Atomic Wave Integration Neurons):** [arXiv:2611.30025](https://arxiv.org/abs/2611.30025) | [GitHub](https://github.com/yumakemore/dawin)
* **Padong (Continuous-Time Phase-Interference Sequence Modeling):** [arXiv:2612.38462](https://arxiv.org/abs/2612.38462) | [Zenodo DOI: 10.5281/zenodo.25516008](https://doi.org/10.5281/zenodo.25516008) | [GitHub](https://github.com/yumakemore/Padong)

## Citation

If you use this theoretical framework, derivation, or diagnostic benchmark suite in your research, please cite:

```bibtex
@article{yu2027diwm,
  title   = {Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems},
  author  = {Yu, Byunggu},
  year    = {2026},
  eprint  = {2612.40287},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  doi     = {10.5281/zenodo.25557870},
  url     = {https://doi.org/10.5281/zenodo.25557870},
  note    = {arXiv preprint arXiv:2612.40287}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
