# Lecture notes on Inverse Problems and Imaging

For browsing the lecture notes, see https://tristanvanleeuwen.github.io/IP_and_Im_Lectures/

Contact me if you are interested in contributing to the lecture notes.

## Building the notes

The notes are written in [MyST Markdown](https://mystmd.org) and built with [Jupyter Book 2](https://jupyterbook.org).
Install the packages in `requirements.txt` (Jupyter Book 2 also needs Node.js; the PDF needs LaTeX), then run

* `make serve` for a live preview,
* `make book` to build the website in `_build/html`,
* `make pdf` to build the PDF in `_build/exports/book.pdf`.
