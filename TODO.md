# Revision plan: lecture notes 2027

Plan for revising the lecture notes and adding a lecture on machine learning for imaging.
Status: `[ ]` open · `[~]` in progress · `[x]` done · `[?]` needs a decision.

---

## 1. Decisions

Content that we may want to add or drop. Once decided, move the resulting work to one of the categories below.

- [?] **Compressed sensing.** The intro used to promise it under "Recent advances" (lecture ten). Give it a section (e.g. in the MRI, variational formulations or machine learning chapter), or drop it?
- [?] **Sampling (MCMC).** Add a short section to `statistical_perspective.md`, as groundwork for the generative models in chapter 7?
- [?] **Stochastic gradient methods.** Add a section to `numerical_optimisation.md`, as groundwork for training in chapter 7?
- [?] **Appendices on basic background.** `linear_algebra.md`, `functional_analysis.md`, `statistics.md` and `fourier_sampling.md` are written but not in the TOC; `convex_analysis.md` and `variational_analysis.md` are near-empty stubs. Add them as an *Appendix* part, or delete them?
- [?] **Assignments on image processing.** `image_processing.md` has exercises but no assignments. Add some, and on which topics?

## 2. Proofreading and review

New material, to be proofread:

- [ ] `machine_learning.md`: the whole chapter, including the exercises and assignments.
- [ ] `variational_formulations.md`: the theorems on existence, stability and convergence of regularised least-squares with their proofs, and the examples (Tikhonov, $\ell_1$, Sobolev, TV).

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
- [ ] Check the book title "10 Lectures…" against the final number of chapters.

## 3. Small stylistic items

- [ ] **Spelling.** Choose British or American (regularisation/regularization, optimisation/optimization) and apply it throughout, including titles. Chapter 7 uses British spelling.
- [ ] **Notation.** Make it consistent across chapters (operators, norms, adjoint, Fourier conventions).
- [ ] **Typos.** Spell-check all chapters. Known ones:
  - `what_is.md`: "Excercises", "Anatomy of an inverse problems", "libaries" (code comments);
  - `ip_function_spaces.md`: "Definitition", "arbritary", "minimun-norm", "mimimum-residual" with a LaTeX `\textit`;
  - `statistical_perspective.md`: "distrubution", "implicltly", "indepence";
  - `numerical_optimisation.md`: "continuos", "arbritary", "usefull", "fulfulled";
  - `image_processing.md`: "libaries" (code comments);
  - background files, if we keep them: "folling" and "usefull" in `fourier_sampling.md`, "unecessary" in `statistics.md`, LaTeX `\emph` in `statistics.md` and `functional_analysis.md`.
- [ ] **Headings.** Remove the duplicate "Image processing" heading in `image_processing.md`; give the last two exercises in `magnetic_resonance_imaging.md` a title.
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
