# Third-party notices

The project code is distributed under the MIT License in `LICENSE`.

The repository implements or adapts published optimization ideas for the
following baselines. The paper and release notes must distinguish independent
reimplementations from official implementations:

- DE, GA, PSO, WOA, and GWO: standard algorithms implemented in this repository;
- MadDE and LSHADE-RSP: independent in-repository implementations;
- LLaMEA: an explicitly labelled LLaMEA-inspired proxy, not official LLaMEA;
- RLDDE and PGDE: independent reimplementations used only in the declared
  follow-up protocols unless promoted into the paper after rerunning.

Python dependencies are installed from their respective upstream packages and
are listed in `requirements_locked.txt`. No third-party source is claimed to
be reproduced verbatim unless its license and provenance are added here.
