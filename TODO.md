# Revision plan: lecture notes 2027

Plan for revising the lecture notes and adding a lecture on machine learning for imaging.
Status: `[ ]` open · `[~]` in progress · `[x]` done · `[?]` needs a decision.

---

## Open decisions

- [x] **D1 – Place of the ML lecture.** Decided: `machine_learning.md` is chapter 7, the last chapter of the *Lectures* part, and Lecture 10 in the intro's tour. The application chapters are now 8–11. A placeholder is in place; Tristan drafts the outline.
- [?] **Compressed sensing** (for later consideration). The intro used to promise it under "Recent advances" (Lecture 10). Decide whether it gets a section in the ML lecture, a place elsewhere (e.g. MRI or variational formulations), or is dropped.
- [?] **D2 – Code in the ML lecture.** The code cells run at build time. Options:
  (a) numpy/scipy/skimage only (learned linear reconstructions, plug-and-play with classical denoisers), so the build stays light;
  (b) PyTorch with small models trained at build time (slow build, heavy dependency);
  (c) PyTorch cells that are not executed, or that load pretrained weights.
  Proposal: (a) for the main text, (c) for an optional deep-learning example/assignment.
- [?] **D4 – Appendix files.** `linear_algebra.md`, `functional_analysis.md`, `statistics.md` and `fourier_sampling.md` are written but not in the TOC, and `convex_analysis.md` and `variational_analysis.md` are near-empty stubs. Add them as an *Appendix* part, or delete them?
- [x] **D5 – Deployment.** Decided: a GitHub Action (`.github/workflows/deploy.yml`) builds the site and deploys it to the `gh-pages` branch on every push to `master`; it stops if the build reports errors. `make website` remains available for manual deploys.

---

## Done: migration to Jupyter Book 2 (December 2026)

Merged into `master` and deployed. Conda env `jb2` (JB 2.2.0); config in `myst.yml`.

- `myst.yml` replaces `_config.yml` and `_toc.yml`; glue figures replaced by embedded cell outputs; panels removed.
- Outdated numpy/scikit-image calls and LaTeX errors fixed.
- Chapter-numbered figures, equations and tables, set in each chapter's front matter (`numbering:` block).
- Global reference list `references.md`, generated from `references.bib` by `scripts/make_references.py` (run by every `make` build target).
- PDF export (`make pdf`) via a local template in `templates/book-tex/`. Chapters are listed explicitly under `exports: articles` in `myst.yml`; the intro and the References page are left out.
- Makefile: `make serve` (live preview), `make book` (static site), `make pdf`, `make website` (deploy), `make clean`.
- `requirements.txt` updated, README link updated, unused files removed.

**When adding or reordering chapters:** update the `numbering:` block in every chapter after it, the `toc` and the `exports: articles` list in `myst.yml`, and the lecture tour in `intro.md`.

## Open: migration leftovers

- [ ] The image pairs in tomography (spectrum/hand) and MRI (transient/steady) are separate figures because the LaTeX export supports neither `{grid}` nor sub-figures. On the website they are stacked instead of side by side.
- [ ] Check the logo and the dropdown answers in the browser.
- [ ] Old page URLs (`intro.html`, `what_is.html`, …) return 404. Consider redirect pages to the new URLs (`/`, `/what-is/`, …), added during `make website`.

## Phase 1 – New lecture: Machine learning for imaging (`machine_learning.md`)

Developed on the branch `machine-learning-chapter`. Detailed bullet-point outlines are in place for all sections, including exercises and assignments (chapter 7, Lecture 10 in the tour), following the flow of the course. `[~]` below means outlined, text still to be written. Each section still needs its content; like the other chapters, it should get theory, code cells, exercises with dropdown answers and an assignment.

- [x] **Learned inverse:** learning the reconstruction map from training pairs. Written out, with answers to its four exercises; to be proofread.
  - [x] Pre- and post-processing (e.g. FBPConvNet).
  - [x] Fully learned reconstruction: AUTOMAP.
- [x] **Generative models:** learning to sample from the posterior for a given prior, amortised sampling from training pairs, and mode collapse and averaging, for uncertainty quantification (ties in to chapter 4, statistical perspective). Written out, with answers to its five exercises; to be proofread.
- [~] **Learned regularisers:** learning the regulariser of a variational formulation (ties in to chapter 5, variational formulations).
  - [~] Plug-and-play: learned denoisers as priors, in place of proximal operators (ties in to chapter 6, numerical optimisation).
- [~] **Unrolled and learned iterative methods:** iterations of an optimisation method as a network with learned parameters (ties in to chapter 6).
- [~] **Overview:** closing table comparing the four approaches.
- [~] **Exercises.** 20 outlined, mostly the linear case of each section. Make a selection or group them by section, and write the remaining dropdown answers (those on the learned inverse and generative models are done).
- [~] **Assignments.** 4 outlined, all on the deconvolution problem of chapter 2. Add starter code.
- [ ] Add references to `references.bib` (those for the learned inverse and generative models are done; still to do: Venkatakrishnan et al. PnP; Romano et al. RED; Ulyanov et al. DIP; Mukherjee et al. learned regularisers survey). Then run `make references`.
- [ ] Add references for LISTA, deep equilibrium models, adversarial regularisers, input-convex networks and Tweedie's formula.
- [ ] Figures (in code cells, or in `images/machine_learning/`):
  - [x] sparse-view tomography: FBP, post-processed FBP and ground truth (small network in numpy, trained at build time in about 10 seconds);
  - [x] ill-posed learned inverse for training images on a curve;
  - [x] circle example: posterior samples (both modes, collapsed onto one, and spread out in between) and posterior mean;
  - [ ] one learned regulariser re-used for two operators and two noise levels, next to a learned inverse.
- [x] Added to the TOC and PDF articles in `myst.yml`, the lecture tour in `intro.md`, with a `numbering:` block (chapter 7); application chapters renumbered 8–11.

## Phase 2 – Revising existing material

### Global / consistency
- [ ] `intro.md`: align the lecture tour with the TOC (order differs, MRI missing).
- [ ] Check the book title "10 Lectures…" against the final number of chapters.
- [ ] Add forward links to the ML lecture from relevant places: statistical perspective (learned priors), numerical optimisation (unrolling, PnP), tomography and MRI (learned reconstruction).
- [ ] Check notation consistency across chapters (operators, norms, adjoint macro, Fourier conventions).
- [ ] Decide on and apply one spelling (regularisation/regularization, optimisation/optimization), used inconsistently in titles too.

### Per chapter
- [ ] `what_is.md`: fix "Excercises", "Anatomy of an inverse problems", "libaries" in code comments.
- [ ] `discrete_ip_regularization.md`: review.
- [ ] `ip_function_spaces.md`: review.
- [ ] `statistical_perspective.md`: review. Possibly add a short section on sampling (MCMC) as groundwork for generative priors.
- [ ] `variational_formulations.md`: review. The theorems on existence, stability and convergence of regularised least-squares are restored, with new proofs (on the branch `machine-learning-chapter`): proofread these. Fill in the examples that are still empty (`...`).
- [ ] `numerical_optimisation.md`: review. Possibly add stochastic gradient methods, as groundwork for ML training.
- [ ] `image_processing.md`: remove the duplicate "## Image processing" heading, add assignments (currently none), fix "libaries".
- [ ] `tomography.md`: review.
- [ ] `wavefield_imaging.md`: review.
- [ ] `magnetic_resonance_imaging.md`: fill in or remove the two empty exercise headings, possibly add a learned-reconstruction pointer.
- [ ] Appendix files: fix typos ("folling", "unecessary", "continuos", LaTeX `\emph` in markdown in `statistics.md`), then act on D4.

## Phase 3 – Finalise

- [ ] Full clean build with no warnings, and check that all code cells run.
- [ ] PDF build (`make pdf`): no LaTeX errors and figures in place.
- [ ] Proofread the new lecture.
- [ ] Deploy and check the live site.
