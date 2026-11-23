
Written:

- refs.bib — 59 entries in 10 commented sections: classical convex-optimization powered descent (5), DRL for rocket/spacecraft landing (8), foundational deep RL algorithms (13), curriculum/reward/exploration (6), robustness & sim-to-real (7), POMDP/delay/safe RL (7), learned flight control on hardware (4), moving-platform landing (3), robotic catching (2), simulation tooling (4).
- literature_review.tex — PLACEHOLDER replaced with the full body: abstract, Introduction, then eight survey sections (classical guidance; DRL for landing; algorithmic foundations; curriculum/reward/exploration; robustness & transfer; partial observability/delay/safety; moving platforms & robotic catching; tooling), a Gap Analysis section that ties each cluster back to your design choices, and a Conclusion. Two booktabs tables summarize the landing-DRL works and the algorithm families. Roughly 10 IEEE two-column pages. \bibliography{refs} is uncommented so citations render.

The gap argument runs through the whole document: moving-platform work gives you the relative terminal condition but an uncontrolled target; robotic-catching work gives an actuated catcher but a passive projectile; rocket-landing DRL gives the dynamics and algorithm but a fixed pad. Your joint policy over rocket and catcher arms sits in the intersection, with the error-allocation-between-subsystems behavior as the specific novelty, plus a decoupled two-policy ablation as the natural comparison.

Two caveats:

1. No LaTeX toolchain here (pdflatex, bibtex, latexmk all absent), so this is unverified by compilation. Run pdflatex → bibtex → pdflatex ×2 on your end.
2. Four entries have partially unverified metadata — I could not confirm full author lists through Crossref/arXiv before the tooling outage, so jiang2024rocket, chowdhury2026rl, and nugroho2024reinforcement use and others or a probable first author, and sagliano2018pseudospectral/hayes2024guidance lack DOIs and page numbers. Check those five against the real records before submitting; everything else came back verified from Crossref or the arXiv API.
