# Brief: sourced olympiad problems mapped to patterns

The owner asked for genuine competition problems from the internet, mapped to the archetypes. The scope:
- **Sources:** the IMO (problems and shortlists) and national olympiads of several countries. Examples are USAMO, USA TST,
  China, All-Russian, Romania, Vietnam, Korea, Japan, Iran, India (INMO), Poland, Bulgaria, Turkey, Serbia, Taiwan and
  Canada, plus regional olympiads (APMO, Balkan, Baltic Way, JBMO, Mediterranean).
- **Years:** 1990 to 2026.
- **Volume:** about 20 per section. Treat 20 as a ceiling, not a quota. Never pad with unverifiable or ill-fitting problems;
  report the count honestly.

Read `CLAUDE.md` and `tools/ARCHETYPE_BRIEF.md` first: house style and the verification rule apply in full.
Thirteen problems are already done in this format: see the end of `chapters/arch/c1-symm.tex`, `c1-jensen.tex` and
`c2-intro.tex`, and their `-sol` files. Copy that format exactly.

## Format

At the end of `chapters/arch/<key>.tex`, after the pattern drill, add:

```latex
\subsubsection*{Olympiad problems}          % for Chapter 4 keys (c4-*): \paragraph{Olympiad problems}
Competition problems from 1990 onwards, each tagged with the pattern of this section that carries it.

\arch{<keynohyphen>-o1}\level{$\star\star$} (IMO Shortlist 2007 A6) faithful restatement ...\hfill[Pattern~\ref{pat:...}]
```

- Keys are `<keynohyphen>-o1`, `-o2` and so on.
- The source tag gives the contest, the year and, where known, the problem number:
  (USAMO 2004 P5), (IMO 2020 P2), (IMO Shortlist 2009 A2), (China 2005), (All-Russian 2002, Grade 10).
- The pattern tag at the end names the section's pattern that carries the problem. If a problem is carried by another
  section's pattern, it belongs to that section; do not take it.
- Order the problems from easiest to hardest, and use the stars honestly. Most olympiad problems are two or three stars.

In `chapters/arch/<key>-sol.tex`, append the solutions in the same order:
`\asol{<key>-oN} \textit{Signal:} ...` followed by a complete original solution and the exact equality case, ending with
`\Lesson{...}`. Solutions must be original writing, never copied from a source.
Add checks to `verify/arch/<key>_checks.py`: the inequality over its domain, the equality case, the extremal values for
"find" problems, and brute force for integer problems.

## Verification of sources (non-negotiable)

- Every attribution must be confirmed online: the year, the contest and the statement. Use WebSearch and WebFetch, or a
  `web-fetch` agent if those tools are not directly available.
- Good sources:
  - the Kalva archive mirror `https://prase.cz/kalva/` (IMO, IMO Shortlist to about 2002, USAMO to 2003, APMO,
    national olympiads to about 2003);
  - official IMO Shortlist PDFs at `https://www.imo-official.org/problems.aspx` (2006 onwards, with links);
  - official national-olympiad pages;
  - the AoPS wiki (`artofproblemsolving.com/wiki`), when reachable.
  - AoPS community pages may return 403; try another source.
- Restate each problem faithfully. Keep the constraint and the conclusion exactly as in the original; changing them
  changes the problem. If the original asks to "find", keep it a "find".
- If a problem cannot be confirmed, drop it. Never cite from memory alone.
- Keep a short source list. In your report, give one confirming URL per problem.

## No duplicates (critical: other writers run at the same time)

1. Before using a problem, grep `chapters/*.tex` and `chapters/arch/*.tex` for its distinctive formula and for its source
   tag. Many famous problems are already in the book (IMO 1995, 2001, 2005; USAMO 2003; and others).
2. Then check the shared claims registry `tools/olympiad_claims.txt`. If the problem is not listed, claim it at once with
   one line:
   `echo "IMO Shortlist 2009 A2 | c2-symmetric | c2symmetric-o3" >> tools/olympiad_claims.txt`
   Claim before writing. If another writer already claimed it, pick another problem.
3. A variation of a problem already in the book is fine only if it is a genuinely different competition problem; then
   cite the book item.

## Files and process

- Edit only your sections' three files each: `chapters/arch/K.tex`, `K-sol.tex` and `verify/arch/K_checks.py`. You may
  also append to `tools/olympiad_claims.txt`.
- Build a section alone with `tools/arch.sh K`: no LaTeX errors, no overfull box over 1pt.
- Run the section's check script: it must report 0 failed.
- Do not run `make pdf`, `git commit` or `git push`. The coordinator does those.

## Report back (under 300 words)

- For each section: the number of problems added, and each one as "source, pattern, one confirming URL".
- The problems you dropped for lack of confirmation.
- The check counts and the build status.
