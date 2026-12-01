UPDATED SUPPLEMENTARY LATEX SOURCE

Compile main.tex with tectonic or a standard LaTeX workflow (latexmk -pdf main.tex).
cvpr.sty and preamble.tex are included. This source was reconstructed from the
supplied supplementary PDF and updated to the measured replacement experiments.

From the repository root:
  python paper/render_supplementary_figures.py
regenerates the figures/tables from included archived model history, archived
How2Sign plot, and new word/decoder CSVs. It does not train models.
Numerical decoder reproduction is python decoder_study.py --out results/decoder_reproduction.
