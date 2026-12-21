# Brief: archetype problems and meta-strategies

This brief is for writers adding archetype problems to *Mastering Inequalities* (repo root: this folder).
Read `CLAUDE.md` first. Its house style and verification rule apply in full.

## The goal

The owner's words: enrich every section with about 20 archetype problems and "use these problems as test beds to
explain meta strategies; be relentless in your pursuit of pattern".

The book already teaches the tools. This layer teaches the decisions: which features of a statement point to which move,
why that move works, how to adapt it when the problem is disguised, and how to tell when it fails.
- A **pattern** is a recognisable *signal* in a problem statement, tied to a *move*.
- An **archetype** is a problem chosen because it is the cleanest carrier of a pattern.
- A **test bed** is an archetype worked in full, with the reasoning narrated.

Be relentless about pattern:
- every problem must show its pattern, or deliberately test whether the reader can spot it;
- every solution must say what transfers to other problems;
- push variations: change the exponent, the constraint, the number of variables, or the domain, and show how the pattern
  bends or breaks;
- include decoys, where the obvious pattern fails, and show what replaces it.

## Files (each writer owns only their sections)

For a section key K (for example `c1-amgm`):
- `chapters/arch/K.tex`: statements, pattern boxes and worked test beds. This file is `\input` at the end of section K.
- `chapters/arch/K-sol.tex`: solutions to the non-worked archetypes. This file is `\input` in the chapter's solutions,
  under "Solutions to the Chapter N Archetypes".
- `verify/arch/K_checks.py`: machine checks. Start it with
  `import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *`
  and end it with `finish()`. Use `chk`, `ident`, `close` and `true`; `verify/vlib.py` has the sample generators.

Do not edit any other file: no chapter files, no preamble, and no other writer's section.
Do not run `make pdf`, because other writers build at the same time. Do not commit.
Build your section alone with `tools/arch.sh K`. References into the chapters show as ?? in that build, which is expected.
Confirm by grep that each label you cite exists in `chapters/*.tex`.

## Macros (defined in preamble.tex)

```latex
\subsection{Archetypes and meta-strategies}\label{sec:KEYNOHYPHEN-arch}
\begin{pattern}{Short title}{KEYNOHYPHEN-slug}
\Signal what in the statement triggers it
\Move   the move, stated as an instruction
\Why    why it works (one or two sentences, the mechanism)
\Breaks when it fails, and what to do instead
\end{pattern}

\begin{testbed}{Short title}{KEYNOHYPHEN-01}
statement
\tcblower
narrated solution (see "Test beds" below)
\end{testbed}

\arch{KEYNOHYPHEN-02}\level{$\star\star$} statement      % prints T<ch>.<n>
```

The solutions file starts with `\subsection*{Archetypes of Section~\ref{...}: <section name>}`, or with the name
alone if the section has no label. Each solution is written as `\asol{KEYNOHYPHEN-02} full solution, equality case ...` and ends with
`\Lesson{the transferable lesson, naming the pattern by \ref{pat:...} when it is one of yours}`.
Keys drop the hyphen of the section key, for example `c1amgm-07` and `c1amgm-split`.
Use `\aref{key}` to refer to an archetype.

## Shape of each section's archetype block (about 20 archetypes, 18 to 22)

1. Open with one short paragraph that names the section's patterns and says how they grow out of the section's theory.
2. Write **4 or 5 patterns**. Each pattern gets:
   - its `pattern` box;
   - one **test bed**, worked in full inside the box after `\tcblower`;
   - **2 or 3 `\arch` problems** that carry the same pattern in growing disguise. At least one of them should hide the signal:
     a substitution is needed first, or the constraint is implicit, or the variables are in a triangle, and so on.
3. End with `\subsubsection*{Pattern drill}`: **4 to 6 `\arch` problems** that mix the section's patterns and are not
   labelled with one. They are recognition practice. At least one is a **decoy**, where the tempting pattern fails;
   its solution shows the failure (for example a counterexample to the tempting term-wise bound) and then solves it properly.
4. Patterns must belong to this section's tool. Generic advice such as "test the equality case first" belongs to the
   Chapter 2 introduction (`c2-intro`). Refer to it rather than repeat it. Do not duplicate a pattern that obviously
   belongs to another section; link to it in words instead.

### Test beds (worked) must narrate the decisions in this order

- **Signal spotted:** what in the statement points to the pattern.
- **Equality case:** where equality holds and how that shapes the move (weights, split, tangent point, and so on).
- **The move,** then the execution, written tightly.
- **Check:** equality is attained, and the domain is respected.
- **Variations:** one or two lines showing how the archetype mutates (another exponent, constraint, n variables, a
  triangle version) and whether the pattern survives each change.

### Archetype solutions (in the -sol file)

- For drill problems, begin by naming the signal that identifies the pattern.
- Give a complete, rigorous solution with the exact equality case (an "iff" needs both directions).
- End with `\Lesson{...}` in one sentence, as a reusable rule, not a summary.

## Difficulty and sources

- Spread the levels as roughly 6 at one star (`\level{$\star$}`), 9 at two stars and 5 at three stars. Three-star problems are olympiad level.
- Problems may be original or classical. Cite a competition, for example (IMO 1995) or (USAMO 2003), only when the year and
  exact statement are certain; otherwise give no attribution.
- **No duplicates.** Before using a problem, grep `chapters/*.tex` and `chapters/arch/*.tex` for its distinctive
  expression; other writers are filling their files at the same time. Never repeat a problem already in the book.
  A *variation* of a book problem is fine and encouraged, as long as it says so with `\ref`, `\exref` or `\aref`.

## Verification (non-negotiable)

Every archetype gets checks in `verify/arch/K_checks.py`:
- the inequality sampled over its whole domain, including near-boundary samples;
- the equality case;
- every identity used (sympy `ident`);
- every claimed extremum (`close`);
- every decoy counterexample (`true`).

If a check fails, fix the mathematics, never the check. The script must end with `0 failed`.

## Style (from CLAUDE.md)

- Objective voice: no "you" or "your". The mathematical "we" is fine.
- British spelling. En dash `--` in joint names. No em dashes.
- Every statement gives its domain. Every solution gives its equality case.
- Make concise, dense, readable proofs. Prefer displays to long inline formulas. Avoid overfull boxes.

## Report back (under 300 words)

- For each section: the number of patterns, test beds and `\arch` problems, and the pattern titles.
- The check count.
- The build status (no LaTeX errors, no overfull box over 1pt).
- Anything the coordinator must handle.
