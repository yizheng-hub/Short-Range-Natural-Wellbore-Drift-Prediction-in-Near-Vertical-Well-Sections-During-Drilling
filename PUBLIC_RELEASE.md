# Public release boundary

This branch is a clean public release assembled independently from the private
research working tree. Its history is intentionally replaced by one root commit
so that removed field data and internal files are not reachable from `main`.

Included material is limited to de-identified source code, tests, manuscript
text, Supplementary Information, input documentation and aggregate frozen
results. The release contains no field records, anonymous row-level derivatives,
trained models, figures, notebooks, plotting code, source-system adapters or
project-specific exclusion rules.

The public code reproduces the primary 23-feature modeling protocol when supplied
with authorised, standardised data. It cannot reproduce the paper's numerical
results without the restricted field database. Analysis-specific orchestration
used to create figures and supplementary sensitivity outputs is deliberately not
published because it combines restricted row-level inputs and figure export.

Before sharing a local clone, run the test and release-audit commands documented
in `README.md`. Do not add data files to this repository; the ignore rules are a
secondary safeguard, not a substitute for checking the staged Git tree.
