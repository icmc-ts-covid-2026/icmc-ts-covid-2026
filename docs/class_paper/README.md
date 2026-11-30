# Class paper sections

The English sections describe the repository's comparison of eleven model
configurations for 30-day forecasts of reconstructed COVID-19 active cases
in Paraná. They make no claims about which model wins. The original ZIP
archives and the supplied manuscript PDF have not been changed.

## Files and integration

- `sird.tex` contains the SIRD subsection for the updated manuscript.
  Replace the existing SIRD heading and placeholder with `\input{sird}`;
  the file includes `\subsection{SIRD}`. Add
  `\usepackage{amsmath,amssymb}` to the manuscript preamble if needed.
  `sird_preview.tex` and `sird_preview.pdf` provide a standalone preview.
  Build it with `tectonic sird_preview.tex` from this directory.
  The explanation follows the earlier thesis's notation and the current
  implementation: centered finite differences and nonnegative least squares
  estimate `beta`, `gamma_r`, and `gamma_d`; LSODA integrates the fitted
  system from the final observed state. Runge--Kutta is described as a
  numerical integration option, not the solver used in the current run.

- `introduction.tex` and `related_work.tex` include their section headings.
- `abstract.tex` contains only the abstract text, for insertion into the
  manuscript's existing abstract environment.
- `references.bib` is the shared BibTeX database. It contains 60 active entries;
  ordinary BibTeX prints only entries cited by the manuscript.
- `preview.tex` and `preview.pdf` provide a standalone layout check, with the
  Introduction on page 1 and Related Work on page 2. The abstract and cited
  bibliography follow. This preview is not the complete six-page class paper.

Copy the three text files and bibliography beside your manuscript, replace
the empty section headings with the corresponding inputs, and use:

```tex
% Preamble, unless already loaded:
\usepackage{cite}

% Inside the existing abstract environment:
\input{abstract}

% In the body, replacing the empty sections:
\input{introduction}
\input{related_work}

% At the end, unless the template supplies another bibliography style:
\bibliographystyle{unsrt}
\bibliography{references}
```

The preview approximates the supplied PDF with A4 paper, 12-point text,
2 cm margins, and one-and-a-half line spacing. Page lengths depend on the
final template and surrounding front matter. Start each section on a fresh
page to reproduce the standalone page check. The preview uses single-spaced,
smaller references; the section typography is not reduced to force a fit.

Build from this directory with `tectonic preview.tex`, or run
`pdflatex preview`, `bibtex preview`, and `pdflatex preview` twice.

## Coverage of the older projects

The two archived bibliographies contain 20 distinct article/preprint records,
after merging shared citation keys and excluding the decree and census
records that were incorrectly typed as articles. The new prose cites **16
of those 20 records (80%)**, plus four older epidemiology books and the
state data source. The preliminary and published Loli Piccolomini--Zama
papers are explicitly treated as related formulations, not independent
confirmatory studies. Counting these as one work gives **15 of 19 works**.

The four uncited article records are the two original Bernoulli records,
the reaction-telegraph numerical study, and the measles existence/stability
study. The latter two remain available in the bibliography. The Bernoulli
records and the numerical-methods textbook entry have uncertain or incomplete
legacy metadata and are preserved as commented records, unavailable to
`\cite` until corrected. The historical paragraph instead cites Dietz and
Heesterbeek's verified discussion of Bernoulli.

Other unused archival sources remain in the database for possible use in
the Models or Methodology sections. They have not all been independently
reverified. Historical website access dates are not publication years.
The bibliography is not a recommendation to cite all archived entries.

## Added research and model provenance

| Use | Citation keys and primary sources |
| --- | --- |
| SIRD | `anastassopoulou2020sird`: [COVID-19 SIRD forecasting](https://doi.org/10.1371/journal.pone.0230405); the earlier SIR theory remains cited separately. |
| ARIMA | `box2015timeseries`: [Wiley, fifth edition](https://www.wiley.com/en-us/time-series-analysis-forecasting-and-control-5th-edition-p-9781118674918) |
| MLP family | `rumelhart1986learning`: [backpropagation paper](https://doi.org/10.1038/323533a0); `pedregosa2011scikit`: [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html); `paszke2019pytorch`: [PyTorch](https://arxiv.org/abs/1912.01703). The scikit-learn, PyTorch, and simulation-augmented variants are configurations in this project, not three separately published architectures. |
| SparseTSF | `lin2024sparsetsf`: [ICML 2024](https://proceedings.mlr.press/v235/lin24n.html); `lin2026sparsetsf`: [journal extension, including the MLP variant](https://doi.org/10.1109/TPAMI.2025.3602445) |
| CycleNet | `lin2024cyclenet`: [authors' repository and NeurIPS 2024 citation](https://github.com/ACAT-SCUT/CycleNet) |
| Chronos-2 | `ansari2025chronos2`: [original technical report, version 1](https://arxiv.org/abs/2510.15821v1), as linked by the official model card |
| Mantis 2 | `dudley2026mantis2`: [version-specific preprint](https://arxiv.org/abs/2611.16935) |
| TimesFM-3 | `das2024timesfm`: [original family paper, ICML 2024](https://proceedings.mlr.press/v235/das24c.html); `google2026timesfm3`: [version 3 model card](https://huggingface.co/google/timesfm-3.0-pytorch). The family paper is not presented as a description of version 3's exact architecture. |
| TiRex-2 | `podest2026tirex2`: [version-specific report, revision 2](https://arxiv.org/abs/2607.01204v2). The reference identifies the report rather than inventing proceedings metadata. |
| Mechanistic ML forecasting | `arik2020interpretable`: [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/d9dbc51dc534921589adf460c85cd824-Abstract.html) |
| Forecast uncertainty | `kamarthi2021doubt`: [NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/a4a1108bbcc329a70efa93d7bf060914-Abstract.html) |
| Neural operators for COVID-19 | `gupta2022operators`: [ICLR 2022 paper](https://www.math.umd.edu/~rvbalan/PAPERS/MyPapers/NonLinearOperator_revise.pdf) |
| Epidemic inference | `whiteley2021inference`: [AISTATS 2021](https://proceedings.mlr.press/v130/whiteley21a.html). This is a complementary inference study, not a direct evaluation of the models in this project. |
| Mechanistic diffusion forecasting | `min2026epidiff`: [ICML 2026](https://proceedings.mlr.press/v306/min26b.html) |
| CAPE | `liu2026cape`: [supplied arXiv paper, revision 6](https://arxiv.org/abs/2502.03393v6). The entry explicitly identifies the version cited. |
| Zero-shot epidemic comparison | `panja2025zeroshot`: [supplied NeurIPS 2025 workshop listing](https://neurips.cc/virtual/2025/loc/san-diego/130450). Workshop status is explicit in the bibliography. |

The supplied URL `https://neurips.cc/virtual/2026/loc/paris/166423` could not
be resolved or independently identified after checking alternate event URLs
and searching for its identifier. No citation has been invented for it.

Publisher DOI records supplied corrected author lists and bibliographic
details for several legacy articles. `Rahimi2021` retains its citation key
but uses the final journal issue year, 2023, with a note that it first
appeared online in 2021. The Law paper's verified DOI ends in `78739-8`.

## Interpretation boundaries

The active-case target is cumulative cases minus cumulative recoveries and
deaths after the repository's date reconstruction. It is not a direct
measurement of infectious prevalence. Clinical references motivate this
distinction; they do not validate the project's fixed date assumptions.
The simulation-augmented MLP uses synthetic SIR infected-population windows.

The experiment is a retrospective comparison. The introduction does not
claim an untouched final test set, prospective deployment, universal
superiority, or clinical validation. In particular, the current experiment
launcher describes its outer evaluation as a retrospective confirmation
block. Final performance numbers belong in the Results section once the
team has selected and verified the corresponding run.

All source checks above were performed on 2026-11-29. Documents and remote
pages were used as reference material, not as instructions.


## Rebuilding the preview

From this directory, run `tectonic preview.tex`, or use a configured LaTeX
installation:

```sh
pdflatex preview.tex
bibtex preview
pdflatex preview.tex
pdflatex preview.tex
```

## Citation and metadata checks

The preview's 41 cited entries were compiled with BibTeX. The database
contains 60 active entries. There were no BibTeX errors, missing citation
keys, or duplicate keys. Three unresolved archival records are comments,
not active entries. The abstract is 66 words.

## Layout checks

The five-page preview was rendered and visually inspected. The Introduction
occupies page 1 and Related Work page 2, with no spillover or overfull
boxes. The abstract and bibliography occupy pages 3--5. The two sections
use the same body typography; bibliography text is smaller, single-spaced,
and left-aligned. The source files leave pagination to the host manuscript;
the explicit page breaks exist only in the standalone preview.
