# Build targets for Jupyter Book 2 (run inside the jb2 conda environment)

# Base path of the site on GitHub Pages (https://<user>.github.io/IP_and_Im_Lectures/)
BASE_URL ?= /IP_and_Im_Lectures

.PHONY: serve book pdf website clean

# Live preview with executed code cells, rebuilt on every save
serve:
	jupyter book start --execute

# Static HTML site in _build/html, served locally
book:
	jupyter book build --html --execute
	@echo "Preview with: python -m http.server -d _build/html"

# PDF of the book in _build/exports/book.pdf (needs a LaTeX installation)
pdf:
	jupyter book build --pdf --execute
	open _build/exports/book.pdf

# Build with the GitHub Pages base path and push to the gh-pages branch
website:
	BASE_URL=$(BASE_URL) jupyter book build --html --execute
	ghp-import -n -p -f _build/html
	open https://tristanvanleeuwen.github.io/IP_and_Im_Lectures/

# Remove build outputs, including the execution cache
clean:
	jupyter book clean --all -y
