# Revision plan: lecture notes 2027

Plan for revising the lecture notes and adding a lecture on machine learning for imaging.
Status: `[ ]` open · `[~]` in progress · `[x]` done · `[?]` needs a decision.

---

## 1. New content

Decided in December 2026. For each item: outline first, then write it out, in the style of chapters 1-6.

- [ ] **Compressed sensing** (`magnetic_resonance_imaging.md`). No separate section, as the chapter already covers the idea. Extend the MRI assignment: compare regular and random undersampling, with $\ell_1$ or TV regularisation.
- [x] **Sampling (MCMC)** (`statistical_perspective.md`). Section on Metropolis-Hastings and Langevin sampling, with an example, an exercise and an assignment.
- [x] **Stochastic gradient methods** (`numerical_optimisation.md`). Subsection after line search with a convergence theorem (sketch of the proof, with reference) and the Kaczmarz method as example, and an exercise. Linked from chapter 7.
- [ ] **Appendix "Background and notation".** One short appendix with the matrix facts, weak convergence and the Fourier conventions, from `linear_algebra.md`, `functional_analysis.md` and `fourier_sampling.md`. Correct the errors in these (pseudo-inverse for $m<n$, signs and constants in the Fourier rules). Then delete these files, `statistics.md`, `convex_analysis.md` and `variational_analysis.md`.
- [ ] **Assignment on image processing** (`image_processing.md`). Deblurring with Tikhonov regularisation in the Fourier domain, using only chapters 1 and 2: choice of $\alpha$, and the effect of an inexact blur kernel.

## 2. Proofreading and review

New material. Tristan has done a first read-through; a second one is still to be done:

- [ ] `machine_learning.md`: the whole chapter, including the exercises and assignments.
- [ ] `variational_formulations.md`: the theorems on existence, stability and convergence of regularised least-squares with their proofs, and the examples (Tikhonov, $\ell_1$, Sobolev, TV).

Written in December 2026 on the branch `new-content`, not proofread yet:

- [ ] `statistical_perspective.md`: the section on sampling, the exercise on Langevin sampling and the assignment.
- [ ] `numerical_optimisation.md`: the section on stochastic gradient methods and the exercise.

Existing chapters, to be reviewed for content:

- [ ] `what_is.md`
- [ ] `discrete_ip_regularization.md`
- [ ] `ip_function_spaces.md`
- [ ] `statistical_perspective.md`
- [ ] `variational_formulations.md` (the rest of the chapter)
- [ ] `numerical_optimisation.md`
- [ ] `image_processing.md`
- [ ] `tomography.md`
- [ ] `wavefield_imaging.md`
- [ ] `magnetic_resonance_imaging.md`

Across chapters:

- [ ] Add forward links to the machine learning chapter: statistical perspective (learned priors), numerical optimisation (unrolling, plug-and-play), tomography and MRI (learned reconstruction).
- [ ] `intro.md`: align the lecture tour with the TOC (the order differs, MRI is missing).
- [x] `intro.md`: complete the acknowledgements.
- [ ] Check the book title "10 Lectures…" against the final number of chapters.

## 3. Small stylistic items

- [x] **Spelling.** British spelling throughout (regularisation, optimisation, …), including titles.
- [ ] **Notation.** Make it consistent across chapters (operators, norms, adjoint, Fourier conventions).
- [x] **Typos.** Spell-checked all chapters and the background files. Grammar is still to be checked as part of the content review.
- [x] **Headings.** Removed the duplicate "Image processing" heading, and gave the last two MRI exercises a title.
- [ ] **References.** Left for last.
  - Check all entries in `references.bib` (authors, title, venue, year, pages, DOI).
  - Add the missing DOIs or links: Akiyama, Beck, Gregor & LeCun, Hansen, Johnson, Nocedal & Wright.
  - Added from memory, so check with extra care: Gregor & LeCun (whole entry), and the venues of Song et al., Amos et al. and Lunz et al.
  - Optional: add Ulyanov et al. (deep image prior), if we want to mention it in chapter 7.
  - Run `make references` afterwards.

## 4. Website and PDF

- [ ] Image pairs in tomography (spectrum/hand) and MRI (transient/steady) are stacked on the website instead of side by side. They are separate figures because the LaTeX export supports neither `{grid}` nor sub-figures.
- [ ] Old page addresses (`intro.html`, `what_is.html`, …) return 404. Consider redirect pages to the new ones (`/`, `/what-is/`, …), added in the deploy workflow.
- [ ] Check the logo and the dropdown answers in the browser.

## 5. Final checks

- [ ] Full clean build with no warnings, with all code cells running.
- [ ] PDF build (`make pdf`): no LaTeX errors and figures in place.
- [ ] Deploy and check the live site.

---

## Done

- [x] **Migration to Jupyter Book 2** (December 2026). Configuration in `myst.yml`, conda env `jb2` (JB 2.2.0), figures, equations and tables numbered by chapter, PDF export via the template in `templates/book-tex/`.
- [x] **Automatic deployment.** `.github/workflows/deploy.yml` builds and deploys the site on every push to `master`, and stops if the build reports errors. It also puts the date on the welcome page. `make website` remains available for manual deploys (without the date).
- [x] **Machine learning chapter** (`machine_learning.md`). Chapter 7, lecture ten in the tour: learned inverse, generative models, learned regularisers, unrolled methods, overview, three exercises and three assignments. Written in the style of the other chapters.
- [x] **Code in the machine learning chapter.** Decided: numpy, scipy and scikit-image only, so the build stays light. Students may use a deep learning library for the assignments.
- [x] **References on one page.** `references.md` is generated from `references.bib` by `scripts/make_references.py`, which is run by every `make` build target and by the deploy workflow. The lists that the theme adds to each page are hidden by `custom.css`.

## Good to know

- **Adding or reordering chapters:** update the `numbering:` block in every chapter after it, the `toc` and the `exports: articles` list in `myst.yml`, and the lecture tour in `intro.md`.
- **Welcome page:** the deploy fails if the sentence "This is version 2 of the lecture notes." in `intro.md` is reworded; change the date-stamp step in `deploy.yml` along with it.
- **PDF:** the intro and the References page are left out; the PDF has its own bibliography.
- **Make targets:** `make serve` (live preview), `make book` (static site), `make pdf`, `make website` (manual deploy), `make clean`.
