# Mastering Inequalities

*A Structured Study Companion*: an olympiad-level textbook on inequalities, in LaTeX.

**[Read the PDF](https://aacharya-cs.github.io/inequalities/Mastering-Inequalities.pdf)** (opens in the browser; always the latest build) · [download](https://github.com/aacharya-cs/inequalities/releases/latest/download/Mastering-Inequalities.pdf)

- **Part I** Some Basic Inequalities: AM–GM and the power means, Cauchy–Schwarz, Chebyshev, rearrangement,
  Hölder and Minkowski, convexity and Jensen, Newton–Maclaurin.
- **Part II** Techniques: induction, the tangent line trick, trigonometric and Ravi substitutions, Schur,
  Karamata, Muirhead, homogenisation and normalisation, Stolarsky, SOS, *pqr*/*uvw*, mixing variables.
- **Part III** Geometric inequalities: triangle identities, Euler, Weitzenböck, Erdős–Mordell and more.
- **Part IV** Applications and a graded set of mixed problems with hints and full solutions.

Every section ends with an *archetypes and meta-strategies* layer: pattern boxes (signal, move, why it works,
when it breaks), worked test beds, and about twenty archetype problems in growing disguise with deliberate decoys,
about 770 in all, followed by about 230 sourced olympiad problems (IMO, shortlists, national and regional
olympiads, 1990 onwards) each tagged with its pattern. Appendix C, the Pattern Atlas, groups the patterns into cross-chapter families. Every chapter
opens with its learning outcomes and closes with a summary, problem types, review questions and a one-page revision
sheet. Every inequality, identity, extremum and counterexample is machine-checked
(`verify/`).

Copyright © 2026 Ayan Acharya. All rights reserved.

## Building

With TeX Live 2023 or later and Python 3 with `numpy` and `sympy`:

```bash
make pdf        # -> Mastering-Inequalities.pdf (intermediate files in build/)
make check      # runs every verification script
tools/chapter.sh 3   # one chapter on its own -> build/test-ch3.pdf
make release    # rebuild and publish the PDF behind both links
```

See `CLAUDE.md` for the source layout and writing conventions.
