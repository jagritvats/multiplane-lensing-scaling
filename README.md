# A Two-Plane Point-Mass Lens with 29 Images and Block-Composition Lower Bounds for Multiplane Gravitational Lensing

**Author:** Jagrit Vats (Independent Researcher, Bengaluru, India · [ORCID 0009-0007-6256-031X](https://orcid.org/0009-0007-6256-031X) · [github.com/jagritvats](https://github.com/jagritvats))  
**Repository:** [github.com/jagritvats/multiplane-lensing-scaling](https://github.com/jagritvats/multiplane-lensing-scaling)  
**Archive:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24862418.svg)](https://doi.org/10.5281/zenodo.24862418) (v1.1.0)

This repository contains the verification code and manuscript accompanying *"A Two-Plane Point-Mass Lens with 29 Images and Block-Composition Lower Bounds for Multiplane Gravitational Lensing."*

---

## Certified configurations

Nine exact rational configurations, 1,075 certified isolated images in total.

| # | Lens $(g_1, \dots, g_K)$ | Prior Lower Bound | Certified lower bound (images) | Parity ($N_+ / N_-$, $\chi$) | Precision / Box Radius |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | $(2, 2)$ Exact $D_2$-Symmetric | $25$ (KLP 2023) | 29 | $15+ / 14-$ ($\chi = +1$) | 120 dps, $\rho = 10^{-40}$ |
| 2 | $(2, 2)$ High-Margin ($\min\lvert\det J\rvert > 0.366$) | $25$ (KLP 2023) | 29 | $15+ / 14-$ ($\chi = +1$) | 120 dps, $\rho = 10^{-40}$ |
| 3 | $(2, 2, 2, 2)$ Block-Composed ($29^2$)\* | $625 = 5^4$ (KLP 2023) | 841 | $421+ / 420-$ ($\chi = +1$) | 70 dps, $\rho = 10^{-22}$ |
| 4 | $(1, 1, 1)$ Three-Plane | — | 14 | $7+ / 7-$ ($\chi = 0$) | 120 dps, $\rho = 10^{-40}$ |
| 5 | $(1, 1, 1, 1)$ Block-Composed ($6^2$)\* | — | 36 | $18+ / 18-$ ($\chi = 0$) | 120 dps, $\rho = 10^{-35}$ |
| 6 | $(1, 1, 1, 1, 1)$ Block-Composed ($6 \times 14$)\* | — | 84 | $42+ / 42-$ ($\chi = 0$) | 120 dps, $\rho = 10^{-35}$ |
| 7 | $(1, 2)$ Two-Plane | — | 12 | $6+ / 6-$ ($\chi = 0$) | 120 dps, $\rho = 10^{-40}$ |
| 8 | $(2, 1)$ Two-Plane | — | 12 | $6+ / 6-$ ($\chi = 0$) | 120 dps, $\rho = 10^{-40}$ |
| 9 | $(1, 3)$ Exact Rational Theorem-3 Tidal-Shear | — | 18 | $9+ / 9-$ ($\chi = 0$) | 120 dps, $\rho = 10^{-40}$ |

**What "certified" means here.** Each count is a certified *lower bound*: every listed image is a certified isolated zero of the lens equation (existence and uniqueness in its box, $\det J \neq 0$, boxes pairwise disjoint). Completeness, i.e. that the configuration has no further images, is **not** proved. The relation $N_+ - N_- = \chi = \prod_{i=1}^K (1 - g_i)$ is checked on the certified set as a *consistency check*; it is not a completeness proof.

\* Records #3, #5 and #6 are obtained by block composition and use near-degenerate second-block planes ($u = 1 - \eta v$ with $\eta = 10^{-11}$ for #3 and $10^{-10}$ for #5/#6; masses scaled by $\sigma^2 = 4 \times 10^{-8}$). They are mathematically valid but astrophysically contrived.

**Asymptotic corollaries (proved in `paper.tex` via flat-FLRW block composition):**
- $N_{\max}(\underbrace{2, 2, \dots, 2}_{K}) \ge 29^{\lfloor K/2 \rfloor} 5^{K \bmod 2}$, i.e. growth rate $\sqrt{29} \approx 5.385$ per plane, compared with $5^K$.
- *Conditional:* $N_{\max}(1, g_2) \ge 6 g_2$ **provided** a sheared $g_2$-point single-plane lens non-degenerately attains the An–Evans value $5g_2 - 1$. That hypothesis is established here only for $g_2 \le 3$; for larger $g_2$ the bound is conditional on it.

---

## Verification

```bash
pip install -r requirements.txt
python -I -B -W error certify_all_standalone.py
python -I -B -W error verify_analytic_1g.py
python -I -B -W error verify_independent.py            # full cross-check
python -I -B -W error verify_independent.py --quick    # reduced seeding for the 841-image record only (used in CI)
```

Runtimes depend on the machine and are given for orientation only.

- **`certify_all_standalone.py`** (the certificate) has no external data files. All nine lens geometries are specified in exact `fractions.Fraction` coordinates and checked for flat-FLRW physicality ($0 < u_1 < \dots < u_K < 1$, $0 < \beta_{ab} < 1$, $m_{i,j} > 0$, distinct poles). Float64 Newton and block-composition predictors supply approximate seeds; each image is then certified in pure real-2D ($\mathbb{R}^2$, no Wirtinger shortcuts) outward-rounded `mpmath.iv` interval arithmetic at 70–120 digits: pole avoidance on every lens plane over the whole box, $\det J \neq 0$ with a definite sign, Krawczyk contraction $\|I - Y J(X)\|_\infty < 1$, strict inclusion $K(X) \subset \operatorname{int}(X)$, and pairwise box disjointness. The parity relation $N_+ - N_- = \prod_i (1 - g_i)$ is then checked as a consistency check.
- **`verify_analytic_1g.py`** is a 60-digit clamped-Newton (non-interval) check of the Theorem 3 $(1, g_2) \to 6g_2$ construction for $g_2 \in \{1, 2, 3\}$. The interval-certified $(1,3) \to 18$ configuration is Record #9 in `certify_all_standalone.py`.
- **`verify_independent.py`** is an independent floating/multiprecision cross-check: a separate implementation that root-finds from many seeds, including plane-1 preimages of plane-2 poles. It is a cross-check, not a certificate.
- No formal (proof-assistant) verification is claimed. The analytic theorems (flat-FLRW block composition and distant-mass tidal shear) are proved in `paper.tex`.

---

## Contents

- `paper.tex`, `paper.bib` — LaTeX manuscript (AIP/J. Math. Phys. REVTeX 4.2 template) and its bibliography
- `paper_amsart.tex` — the same manuscript in `amsart` format (self-contained bibliography)
- `certify_all_standalone.py` — standalone real-2D outward-rounded Krawczyk certifier (9 configurations)
- `verify_analytic_1g.py` — 60-digit check of the Theorem 3 $(1, g_2) \to 6g_2$ realizations
- `verify_independent.py` — independent floating/multiprecision cross-check (not a certificate)
- `multiplane_search_v2.cpp` — C++ evolutionary/Newton search code used to find candidate configurations (exploratory; not part of the certification)
- `colab_astro_accelerator.ipynb` — optional PyTorch `float64` GPU search notebook (exploratory; not part of the certification)
- `.github/workflows/verify.yml` — CI running the certifier and the cross-checks
- `CITATION.cff`, `.zenodo.json`, `LICENSE`, `requirements.txt`, `.gitignore` — metadata and archival files
