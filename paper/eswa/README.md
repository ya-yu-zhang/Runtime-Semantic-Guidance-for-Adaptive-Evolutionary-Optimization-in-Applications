# ESWA manuscript source package

This directory contains the public source package for the manuscript
“Runtime Semantic Guidance for Adaptive Evolutionary Optimization in UAV and
Wireless Sensor Network Applications” and its supplementary material.

## Included

- `SLIM_SACCCA_ESWA.tex`: main manuscript source;
- `SLIM_SACCCA_ESWA_sm.tex`: supplementary-material source;
- `references.bib` and the bundled Elsevier CAS class/style files;
- figures used by the two TeX documents;
- `ESWA_Highlights.txt` and the submission/reproducibility checklist.

The public source keeps the author names and affiliations needed to identify
the manuscript, but omits direct email addresses and ORCID identifiers. The
private submission package retains the complete editorial metadata.

## Build order

Compile the supplementary document first so that the external references used
by the main manuscript are available, then compile the main document. A
typical local sequence is:

```text
pdflatex SLIM_SACCCA_ESWA_sm.tex
bibtex SLIM_SACCCA_ESWA_sm
pdflatex SLIM_SACCCA_ESWA_sm.tex
pdflatex SLIM_SACCCA_ESWA_sm.tex

pdflatex SLIM_SACCCA_ESWA.tex
bibtex SLIM_SACCCA_ESWA
pdflatex SLIM_SACCCA_ESWA.tex
pdflatex SLIM_SACCCA_ESWA.tex
```

The repository-level code, configuration, tests, and frozen reference-data
digest remain the authoritative reproducibility materials. This directory is
the manuscript source and does not contain generated auxiliary files,
submission correspondence, API keys, or raw private run archives.
