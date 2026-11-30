# Optuna tuning results

Nested rolling-origin tuning on `giva-squirtle` (RTX PRO 4500, Apptainer).
Reproduce the tables with `uv run python -m scripts.summarize_optuna`.

| model | inner MAE | outer MAE | baseline | change |
| --- | --- | --- | --- | --- |
| sird | 51.6 | 274.9 | 302.9 | +9.2% |
| mantis2 | 50.3 | 305.7 | 350.8 | +12.9% |
| sparsetsf | 36.8 | 324.6 | 355.3 | +8.6% |
| cyclenet | 36.1 | 336.8 | 421.8 | +20.2% |
| timesfm3 | 54.8 | 382.0 | 396.8 | +3.7% |
| chronos2 | 44.7 | 406.0 | 408.4 | +0.6% |
| tirex2 | 62.4 | 416.0 | 414.6 | −0.3% |

Seasonal naive 336.0, persistence 422.6 (untuned). Selected configs:
sird `fit_days=42`; mantis2 `context=56`; sparsetsf `mlp/context=112/lr≈1.7e-4`;
cyclenet `mlp/context=112/lr≈1.5e-3/batch=128/no-revin`; chronos2/timesfm3
`context=1024`; tirex2 `context=1024`.

## Notes

- Tuning helped every model except TiRex-2. SIRD still leads.
- TiRex-2 had 6/7 trials fail before the container had a compiler; the rerun
  (`...-retry6`) completed all contexts. Inner-best context (1024) scored worse
  on outer than 128 — context ranking does not transfer.
- A flat 21-day mean scores ≈269.9 on the same block, matching or beating every
  model; residual error is dominated by daily noise, not model choice. Adding
  the noisy last week back in monotonically hurts.
- Outer block is reused confirmation data, so these numbers are optimistic. A
  later snapshot or new temporal block is needed for an unbiased estimate.

Raw per-study artifacts: `reports/optuna/artifacts/`.
