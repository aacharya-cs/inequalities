#!/bin/sh
# Build one chapter on its own: tools/chapter.sh 1   (or 2, 3, 4)
# Writes build/test-ch<N>.pdf and build/test-ch<N>.log. Cross-chapter references show as ?? here; that is expected.
set -e
cd "$(dirname "$0")/.."
N="$1"
case "$N" in
  1) FILES="chapters/ch1 chapters/ch1-solutions" ;;
  2) FILES="chapters/ch2a chapters/ch2b chapters/ch2-solutions-a chapters/ch2-solutions-b" ;;
  2a) FILES="chapters/ch2a chapters/ch2-solutions-a"; N=2 ;;
  2b) FILES="chapters/ch2b chapters/ch2-solutions-b"; N=2 ;;
  3) FILES="chapters/ch3 chapters/ch3-solutions" ;;
  4) FILES="chapters/ch4 chapters/ch4-solutions" ;;
  *) echo "usage: $0 1|2|2a|2b|3|4"; exit 1 ;;
esac
JOB="test-ch$1"
mkdir -p build
{
  printf '%s\n' '\documentclass[11pt,openany]{book}' '\input{preamble}' '\begin{document}' '\mainmatter'
  printf '\\setcounter{chapter}{%s}\n' "$((N-1))"
  for f in $FILES; do printf '\\input{%s}\n' "$f"; done
  printf '%s\n' '\end{document}'
} > "build/$JOB.tex"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build "build/$JOB.tex" >/dev/null 2>&1 || true
grep -E '^!|Output written' "build/$JOB.log" | head -20
