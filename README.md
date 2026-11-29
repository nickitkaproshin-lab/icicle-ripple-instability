# Interfacial Mechanism of Wavelength Selection and Threshold Instability in Icicle Ripple Formation

Numerical solvers and pseudospectral simulation scripts accompanying the manuscript:  
**"Interfacial Mechanism of Wavelength Selection and Threshold Instability in Icicle Ripple Formation"**  
*Nikita V. Proshin* (ORCID: [0009-0002-4093-5399](https://orcid.org))

## Overview
This repository provides first-principles Python implementations of a two-stage interfacial model explaining why circumferential ripples on growing icicles emerge only above a threshold concentration of ionic impurities ($\text{NaCl}$) and lock onto an invariant wavelength of $\lambda \approx 0.92\text{--}1.00\text{ cm}$:
1. **Rivulet Hydrodynamics & Wavelength Selection:** Self-consistent coupling of Cox–Voinov dynamic contact-angle wetting and the viscous Rayleigh–Plateau–Davis instability.
2. **Constitutional Supercooling & Dendritic Pinning:** Lévêque convective-diffusive boundary layer and Tiller–Chalmers criterion triggering a porous mushy layer at the ice–brine interface.
3. **Spatiotemporal Evolution:** $2/3$-dealiased pseudospectral solver for the nonlinear Kardar–Parisi–Zhang (KPZ) interface equation with advective crest drift.

## Files
* `Icicle.py` — computes the linear stability spectrum $\mathrm{Re}\,\omega(\lambda)$ across bulk salinities ($0\text{--}15\text{ g/L}$ $\text{NaCl}$) and integrates the nonlinear interface evolution $\zeta(z, t)$ over $8\text{ h}$.
* `icicle_results.png` — publication figure showing the linear dispersion curves (left) and spatiotemporal ripple growth (right).

![Simulation Results](icicle_results.png)

## Requirements & Usage
```bash
pip install numpy matplotlib
python Icicle.py
```

## License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
