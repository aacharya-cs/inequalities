# CLAUDE.md: working notes for editing this book

*Mastering Inequalities: A Structured Study Companion*, an olympiad-level textbook on inequalities in LaTeX (pdflatex),
companion in spirit to the owner's physics, chemistry and AMC books. Author: Ayan Acharya. All rights reserved
(the owner intends to publish and sell; never add an open licence). Every mathematical claim is machine-checked.

## Build and check

```bash
make pdf                      # latexmk -> build/main.pdf, copied to Mastering-Inequalities.pdf
tools/chapter.sh 1            # one chapter alone (1, 2, 2a, 2b, 3, 4) -> build/test-ch1.pdf; cross-chapter refs show ??
make check                    # every verification script; all must print OK
grep -c undefined build/main.log   # expect 0 after a full build
```

## Layout

- `main.tex` only `\input`s; `preamble.tex` holds every package, environment and macro (add macros there, never in a chapter).
- `frontmatter/` title, copyright, how-to-use. `chapters/chN.tex` + `chapters/chN-solutions.tex`; Chapter 2 is split
  `ch2a.tex` (Introduction to Majorisation), `ch2b.tex` (Muirhead onwards, plus the chapter's closing sections), with
  `ch2-solutions-a.tex` / `ch2-solutions-b.tex`. `back/appendix.tex` (summary sheet, how it was checked, study plan).
- `verify/`: `check_ids.py`, `numeric.py` (original checks), `vlib.py` (shared helpers), `chN_checks.py` (one per chapter file
  group: ch1, ch2a, ch2b, ch3, ch4). Each ends with `finish()` and exits non-zero on any failure.

## Numbering (label-based; never type a number)

- Exercise: `\exer{e1-31}\level{$\star\star$} statement`; solution `\sol{e1-31} ...`; reference `\exref{e1-31}` prints E1.31.
  Keys only need to be unique: Chapter 1 `e1-NN`, Chapter 2 first half `e2-NN` (original) / `e2-aNN` (new), second half
  `e2-bNN` (new), Chapter 3 `e3-NN`, Chapter 4 `e4-NN`. Printed numbers follow source order.
- Chapter 4 problems: `\prob{p24}\level{..}`, hint `\phint{p24}`, solution `\psol{p24}`, reference `\pref{p24}`.
- Boxes: `\begin{theorem}{Title}{key}` -> `\ref{thm:key}`; `lemma` -> `lem:`; `example` -> `ex:`. New keys carry a
  chapter prefix (`c1-`, `c2-`, `c3-`, `c4-`) so they cannot collide. Sections: `\label{sec:...}`.

## House style

- **Objective voice**: no "you"/"your" (as in the physics and chemistry books). Mathematical "we" is fine.
- British spelling (normalise, centre, homogenise). En dash `--` for joint names (Cauchy--Schwarz); no em dashes.
- Say why before how. Every theorem states its equality case. Every example ends by naming where equality holds.
- Boxes: `theorem`/`lemma` (blue), `example` (green, statement, `\tcblower`, `solution`), `strategy` (gold),
  `warning` (red, Pitfall), `insight` (Why it works), `history` (Historical note: only facts that are certain),
  `outcomes` (chapter opening), `review` (Review questions with answers), `revision` (one-page sheet per chapter).
- Chapter opening: `\chapter{..}`, `\chapterlead{..}`, `outcomes` box. Chapter closing (before solutions):
  `\section{Summary}`, `\section{Problem Types}` (shape of statement -> first technique -> reference), a `review` box,
  and a one-page `revision` box (`\begin{revision}[Chapter 3]`: the title is an optional argument).
- Competition problems: cite as (IMO 2001), (USAMO 2003), etc. only when the attribution is certain; restate the problem,
  write an original solution. Index key terms with `\index{...}` (named inequalities, techniques).

## Verification rule

Any new inequality, identity, extremum or counterexample gets a line in the chapter's `verify/chN_checks.py`
(numeric sampling with `chk`, symbolic with `ident`, extrema with `close`). Run it; it must report 0 failed.

## Archetypes and meta-strategies (added 2026-12-22)

Every content section ends with `\input{chapters/arch/<key>}` (statements, worked test beds, pattern boxes) and the chapter's
solutions file ends with `\input{chapters/arch/<key>-sol}`. Keys: c1-intro, c1-amgm, ..., c4-prob (`ls chapters/arch`).
- `\begin{pattern}{Title}{key}` with `\Signal`, `\Move`, `\Why`, `\Breaks` -> "Pattern 1.3"; `\ref{pat:key}`.
- `\begin{testbed}{Title}{key}` statement `\tcblower` narrated solution `\end{testbed}` -> worked archetype "T1.7".
- `\arch{key}\level{..}` statement -> "T1.8"; solution `\asol{key} ... \Lesson{..}`; reference `\aref{key}`.
- Keys are prefixed by the section key without the hyphen: `c1amgm-07`, pattern keys `c1amgm-split`.
- Checks: `verify/arch/<key>_checks.py` (run by `make check`). One section alone: `tools/arch.sh c1-amgm`.
