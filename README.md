# Unified Three-Dimensional Interfacial Theory of Icicle Growth

Parameter-free Python numerical solvers and pseudo-spectral 3D simulation scripts accompanying the manuscript:

**"Unified Three-Dimensional Interfacial Theory of Icicle Growth, Ripple Wavelength Selection, and Internal Solidification Tomography"**  
*Nikita V. Proshin* (ORCID: [0009-0002-4093-5399](https://orcid.org))

---

## Overview

This repository provides self-consistent, first-principles implementations of a closed 3D model of icicle growth, rivulet hydrodynamics, constitutional supercooling, and nonlinear saturation.

---

## Repository Structure

* `fig1_dispersion.py` — Computes the linear growth rate spectrum and 1D nonlinear ripple evolution (`icicle_results.png`).
* `fig2_axial_and_phase.py` — Integrates axial brine enrichment, upper collar transition, and the 2D morphological phase map (`unified_icicle_results.png`).
* `fig3_3d_solver.py` — Runs the hybrid pseudo-spectral 3D solver with voxel growth-history tomography (`icicle_3d_natural_final.png`).
* `requirements.txt` — Python dependencies (`numpy`, `scipy`, `matplotlib`).

---

## Quick Start

```bash
pip install -r requirements.txt
python fig1_dispersion.py
python fig2_axial_and_phase.py
python fig3_3d_solver.py
```

---

## License

MIT License — see the [LICENSE](LICENSE) file for details.
