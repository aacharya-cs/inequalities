.PHONY: pdf check clean release
pdf:
	python3 tools/atlas.py
	latexmk -pdf -interaction=nonstopmode -outdir=build main.tex
	cp build/main.pdf Mastering-Inequalities.pdf
check:
	python3 verify/check_ids.py
	python3 verify/numeric.py
	for f in verify/ch*_checks.py; do echo "== $$f"; python3 $$f || exit 1; done
	for f in verify/arch/*_checks.py; do [ -e "$$f" ] || continue; echo "== $$f"; python3 $$f || exit 1; done
clean:
	latexmk -C -outdir=build main.tex

# Publish the PDF: GitHub Pages (opens in the browser) and the v1.0 release (download).
# https://aacharya-cs.github.io/inequalities/Mastering-Inequalities.pdf
release: check pdf
	tools/publish.sh
