.PHONY: pdf check clean release
pdf:
	latexmk -pdf -interaction=nonstopmode -outdir=build main.tex
	cp build/main.pdf Mastering-Inequalities.pdf
check:
	python3 verify/check_ids.py
	python3 verify/numeric.py
	for f in verify/ch*_checks.py; do echo "== $$f"; python3 $$f || exit 1; done
clean:
	latexmk -C -outdir=build main.tex

# Replace the PDF on the v1.0 release; the fixed link always serves it:
# https://github.com/aacharya-cs/inequalities/releases/latest/download/Mastering-Inequalities.pdf
release: pdf
	gh release upload v1.0 Mastering-Inequalities.pdf --clobber
