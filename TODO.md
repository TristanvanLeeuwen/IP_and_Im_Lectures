# Revision plan: lecture notes 2027

Plan for revising the lecture notes and adding a lecture on machine learning for imaging.
Status: `[ ]` open · `[~]` in progress · `[x]` done · `[?]` needs a decision.

---

## Open decisions

- [?] **D1 – Place of the ML lecture.** Proposal: it becomes Lecture 10 (the "Recent advances" slot the intro already promises), as `machine_learning.md` at the end of the *Lectures* part. Does compressed sensing stay in this lecture, move elsewhere, or get dropped?
- [?] **D2 – Code in the ML lecture.** The code cells run at build time. Options:
  (a) numpy/scipy/skimage only (learned linear reconstructions, plug-and-play with classical denoisers), so the build stays light;
  (b) PyTorch with small models trained at build time (slow build, heavy dependency);
  (c) PyTorch cells that are not executed, or that load pretrained weights.
  Proposal: (a) for the main text, (c) for an optional deep-learning example/assignment.
- [?] **D3 – Jupyter Book version.** The jbook environment has JB 0.12.2 (2021). Leaning towards a direct move to **Jupyter Book 2** (MyST-MD) rather than 1.x, since 1.x is in maintenance mode and we are touching every chapter anyway. Migration cost found so far:
  - `_config.yml` + `_toc.yml` → `myst.yml`. JB2 should be able to convert these, but needs checking.
  - 14 uses of `myst_nb.glue` / `{glue:figure}` (in discrete_ip_regularization, image_processing, numerical_optimisation, statistical_perspective) → MyST labelled outputs / `{embed}`.
  - `sphinx_panels` (tomography, MRI) → native MyST grids/cards.
  - Check: bibliography, dropdown answers, math macros (`\adjoint` in functional_analysis.md), PDF export (Typst/LaTeX templates instead of `make pdf`), Makefile targets.
  - Needs Node.js in the environment.
  **Trial done (2026-12-21, branch `jb2-migration`, conda env `jb2`, JB 2.2.0):** all 11 pages build and execute with no errors, in about 50 s. What was done:
  - `myst.yml` written by hand (`jupyter book init` did not convert the old config).
  - All 16 glue figures converted to labelled cells + `{figure} #label` and checked to render with captions (script: convert_glue.py, in the session scratchpad).
  - `{panels}` → `{grid} 1 2 2 2`.
  - Outdated API calls fixed (would break any up-to-date env): skimage `multichannel`, `iterations`→`num_iter`, `iradon(filter=)`→`filter_name=`, `np.int`, `np.math`.
  - Math typos fixed: `\J''`, stray `}` in ip_function_spaces, `\sqrt` limit in tomography, `&=&` alignment in image_processing.
  - Duplicate label `picard` (figure in Lecture 2 vs definition in Lecture 4): figure renamed to `picard_figure`.
  Still open for the migration:
  - [x] Chapter-numbered figures, equations and tables ("Figure 2.1", "(2.23)") and numbered chapter titles. Set in each chapter's front matter (`numbering:` block), numbered 1–10 continuously across Lectures and Applications. **When adding or reordering chapters (e.g. the ML lecture), update these numbers in every chapter after it.**
  - [ ] Bibliography page: `{bibliography}` is not supported (references now appear per page). Page currently excluded; decide whether to keep a global reference list.
  - [x] Deleted `_config.yml` and `_toc.yml`.
  - [x] Makefile updated: `make serve` (live preview with execution), `make book` (static HTML), `make website` (build with `BASE_URL=/IP_and_Im_Lectures`, then ghp-import), `make pdf`, `make clean`.
  - [ ] Page URLs change with JB2 (e.g. `what_is.html` → `/what-is/`, `intro.html` → `/`). Existing links to the old site, including the one in README.md, will break. Update README; consider redirects.
  - [x] PDF export: `make pdf` → `_build/exports/book.pdf` (XeLaTeX, ~133 pages). Uses a local copy of the `plain_latex_book` template in `templates/book-tex/`, with `top_level: parts` (Lectures/Applications as parts, pages as chapters). The template turns admonitions into breakable tcolorboxes and sets figures inside them in place.
  - [?] The intro page is not in the PDF (the exporter skips the site's home page). Add it as an unnumbered preface, or leave it out?
  - [ ] LaTeX export does not support `{grid}` or sub-figures: the image pairs in tomography (spectrum/hand) and MRI (transient/steady) are now separate figures, so on the website they are stacked instead of side by side.
  - [ ] Check the logo, the intro's JavaScript "last updated" snippet, and dropdown answers in the browser.
- [?] **D4 – Appendix files.** `linear_algebra.md`, `functional_analysis.md`, `statistics.md` and `fourier_sampling.md` are written but not in the TOC, and `convex_analysis.md` and `variational_analysis.md` are near-empty stubs. Add them as an *Appendix* part, or delete them?
- [?] **D5 – Deployment.** Keep the manual `make website` (ghp-import), or add a GitHub Action that builds and deploys on push to `master`?

---

## Phase 0 – Build infrastructure

- [ ] Set up a working local environment (`jupyter-book` isn't installed here) and do a clean baseline build. Record its warnings and errors.
- [ ] Complete `requirements.txt` (missing: `scipy`, `scikit-image`, `sphinx-design`, and later the ML dependencies) and pin versions.
- [~] Add a `.gitignore` (`_build/`, `.ipynb_checkpoints`, `__pycache__`). JB2 init created one with `_build`; extend it.
- [x] Exclude non-content files (`README.md`, `TODO.md`, `templates/`) from the build (`exclude` in `myst.yml`).
- [ ] Fix filename case mismatches that only work on case-insensitive macOS: `what_is.md` references `walnut.png` (file is `Walnut.png`), and MRI references `nyquistMRI.png` (file is `nyquistMRI.PNG`). These would break a Linux/CI build.
- [ ] Replace the deprecated `sphinx_panels` (used in `tomography.md` and `magnetic_resonance_imaging.md`) with `sphinx-design` (depends on D3).
- [ ] Optional: a GitHub Action for build + deploy (D5).

## Phase 1 – New lecture: Machine learning for imaging (`machine_learning.md`)

Draft outline. It follows the existing chapter structure: theory, code cells, exercises with dropdown answers, assignments.

- [ ] **1. Motivation.** Limits of hand-crafted regularisers (Lectures 2, 5, 7). Learning the prior, or the inverse, from data.
- [ ] **2. Learning from data.** Supervised learning, empirical risk minimisation, generalisation. Bridge example: *learning an optimal linear (Tikhonov-type) reconstruction from training pairs*, linked to the Bayesian/Wiener estimator in Lecture 5. Numpy-only.
- [ ] **3. Neural networks in brief.** MLPs, CNNs, U-Net. Training with SGD/Adam, connecting to Lecture 8.
- [ ] **4. A taxonomy of learned reconstruction methods:**
  - [ ] 4a. Post-processing / end-to-end (e.g. FBPConvNet); null-space and data-consistency networks.
  - [ ] 4b. Learned regularisers (dictionary learning, adversarial and learned convex regularisers).
  - [ ] 4c. Plug-and-play and RED: denoisers as priors, building on proximal methods (Lecture 8). Code example with skimage denoisers.
  - [ ] 4d. Unrolled / learned iterative schemes (LISTA, learned gradient / primal-dual, variational networks).
  - [ ] 4e. Generative priors: deep image prior, GAN/VAE priors, score-based and diffusion models for posterior sampling (connecting to UQ in Lecture 5).
- [ ] **5. Theory and pitfalls.** Stability and hallucinations, convergence guarantees for PnP, distribution shift, the need for data consistency.
- [ ] **6. Applications.** Short pointers to CT (Lecture 6) and MRI (accelerated MRI) examples.
- [ ] **7. Exercises** (3–4, with answers in dropdowns), e.g.: learned linear reconstruction derivation; non-expansiveness of a denoiser and PnP convergence; unrolling gradient descent as a network.
- [ ] **8. Assignment.** E.g. PnP-ADMM for CT with different denoisers, or (optional, PyTorch) training a small unrolled network on 1D deconvolution.
- [ ] Add references to `references.bib` (Arridge–Maass–Öktem–Schönlieb 2019 *Acta Numerica*; Adler & Öktem; Jin et al. FBPConvNet; Venkatakrishnan et al. PnP; Romano et al. RED; Ulyanov et al. DIP; Song et al. score-based models; Antun et al. instabilities; Mukherjee et al. learned regularisers survey).
- [ ] Add figures to `images/machine_learning/`.
- [ ] Add to the TOC (`myst.yml`) and to the lecture tour in `intro.md`; give it a `numbering:` front-matter block and renumber the chapters after it.

## Phase 2 – Revising existing material

### Global / consistency
- [ ] `intro.md`: update the version note ("version 1" → 2), align the lecture tour with `_toc.yml` (order differs, MRI missing), replace the Lecture 10 placeholder, and reconsider the JavaScript "last updated" snippet.
- [ ] Check the book title "10 Lectures…" against the final number of chapters.
- [ ] Add forward links to the ML lecture from relevant places: statistical perspective (learned priors), numerical optimisation (unrolling, PnP), tomography and MRI (learned reconstruction).
- [ ] Check notation consistency across chapters (operators, norms, adjoint macro, Fourier conventions).
- [ ] Decide on and apply one spelling (regularisation/regularization, optimisation/optimization), used inconsistently in titles too.

### Per chapter
- [ ] `what_is.md`: fix "Excercises", "Anatomy of an inverse problems", "libaries" in code comments.
- [ ] `discrete_ip_regularization.md`: review (recently updated).
- [ ] `ip_function_spaces.md`: review (recently updated).
- [ ] `statistical_perspective.md`: review. Possibly add a short section on sampling (MCMC) as groundwork for generative priors.
- [ ] `variational_formulations.md`: review.
- [ ] `numerical_optimisation.md`: review. Possibly add stochastic gradient methods, as groundwork for ML training.
- [ ] `image_processing.md`: remove the duplicate "## Image processing" heading, add assignments (currently none), fix "libaries".
- [ ] `tomography.md`: review, migrate panels.
- [ ] `wavefield_imaging.md`: review.
- [ ] `magnetic_resonance_imaging.md`: fill in or remove the two empty exercise headings (around lines 590 and 593), migrate panels, possibly add a learned-reconstruction pointer.
- [ ] Appendix files: fix typos ("folling", "unecessary", "continuos", LaTeX `\emph` in markdown in `statistics.md`), then act on D4.

## Phase 3 – Finalise

- [ ] Full clean build with no warnings, and check that all code cells run.
- [ ] PDF build (`make pdf`) check: no LaTeX errors and figures in place.
- [ ] Proofread the new lecture.
- [ ] Deploy and check the live site.
