#!/bin/sh
# Build one section's archetypes on their own: tools/arch.sh c1-amgm
# Writes build/arch-<key>.pdf (statements, then solutions). References into the chapters show as ??; that is expected.
set -e
cd "$(dirname "$0")/.."
KEY="$1"
[ -f "chapters/arch/$KEY.tex" ] || { echo "usage: $0 <key>  (see chapters/arch/)"; exit 1; }
N=$(echo "$KEY" | sed -E 's/^c([0-9]).*/\1/')
JOB="arch-$KEY"
mkdir -p build
{
  printf '%s\n' '\documentclass[11pt,openany]{book}' '\input{preamble}' '\begin{document}' '\mainmatter'
  printf '\\setcounter{chapter}{%s}\n' "$((N-1))"
  printf '%s\n' '\chapter{Archetype test build}' '\section{Section}'
  printf '\\input{chapters/arch/%s}\n' "$KEY"
  printf '%s\n' '\section*{Solutions}'
  printf '\\input{chapters/arch/%s-sol}\n' "$KEY"
  printf '%s\n' '\end{document}'
} > "build/$JOB.tex"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build "build/$JOB.tex" >/dev/null 2>&1 || true
grep -E '^!|Output written' "build/$JOB.log" | head -20
grep -E '^Overfull' "build/$JOB.log" | head -10 || true
