.PHONY: pdf check clean
pdf:
	latexmk -pdf -interaction=nonstopmode -outdir=build main.tex
	cp build/main.pdf Mastering-Inequalities.pdf
check:
	python3 verify/check_ids.py
	python3 verify/numeric.py
	for f in verify/ch*_checks.py; do echo "== $$f"; python3 $$f || exit 1; done
clean:
	latexmk -C -outdir=build main.tex
