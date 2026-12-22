# Lecture notes on Inverse Problems and Imaging

For browsing the lecture notes, see https://tristanvanleeuwen.github.io/IP_and_Im_Lectures/

Contact me if you are interested in contributing to the lecture notes.

## Building the notes

The notes are written in [MyST Markdown](https://mystmd.org) and built with [Jupyter Book 2](https://jupyterbook.org).

### Installing the requirements

You need Python (3.11 or later), Node.js (version 20 or later) and the Python packages listed in `requirements.txt`.
With [conda](https://docs.conda.io), create an environment with Python and Node.js from conda-forge, then install the packages:

```bash
conda create -n jb2 -c conda-forge --override-channels python=3.12 "nodejs>=22"
conda activate jb2
pip install -r requirements.txt
```

Use conda-forge for Node.js: the default conda channel only has a very old version, which Jupyter Book 2 does not accept.
If you already have Node.js 20 or later on your system, a plain Python virtual environment works too:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check the installation with `jupyter book --version`.
Building the PDF also needs a LaTeX installation with `latexmk` and XeLaTeX, for example [MacTeX](https://tug.org/mactex/) or [TeX Live](https://tug.org/texlive/).

### Building

With the environment activated, run

* `make serve` for a live preview while editing,
* `make book` to build the website in `_build/html` (preview it with `python -m http.server -d _build/html`),
* `make pdf` to build the PDF in `_build/exports/book.pdf`.

Pushing to `master` builds and deploys the website automatically (see `.github/workflows/deploy.yml`).
