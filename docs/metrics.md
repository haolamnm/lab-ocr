# Metrics (locked)

Notation: page $i$; $W_i$ and $\hat W_i$ are the multisets of reference and predicted words after normalization (NFKC, collapsed whitespace, casefold); $\cap$ is multiset intersection. Per-page values are macro-averaged over the $N$ pages of a split, $\bar M = \frac{1}{N}\sum_i M_i$, and reported with a 95% percentile bootstrap interval (1,000 page resamples).

| # | Metric | Column | Definition | Better | Split |
|---|---|---|---|---|---|
| 1 | Character Error Rate | `cer` | $\mathrm{CER}_i = \dfrac{S + D + I}{N_{\text{char}}}$ (character edit operations over reference length) | ↓ | `main` |
| 2 | Word Error Rate | `wer` | $\mathrm{WER}_i = \dfrac{S + D + I}{N_{\text{word}}}$ | ↓ | `main` |
| 3 | Precision | `prec` | $P_i = \dfrac{\lvert \hat W_i \cap W_i \rvert}{\lvert \hat W_i \rvert}$ | ↑ | `main` |
| 4 | Recall | `rec` | $R_i = \dfrac{\lvert \hat W_i \cap W_i \rvert}{\lvert W_i \rvert}$ | ↑ | `main` |
| 5 | F1 | `f1` | $F_{1,i} = \dfrac{2 P_i R_i}{P_i + R_i}$ | ↑ | `main` |
| 6 | Inference Time | `tlat` | $\bar t = \dfrac{1}{\lvert \mathcal{L} \rvert} \sum_{i \in \mathcal{L}} t_i$, seconds per page at batch size 1, after one warm-up page | ↓ | `lat` |
| 7 | Damage Cost | `dcost` | $\Delta F_1 = \dfrac{1}{\lvert \mathcal{C} \rvert} \sum_{i \in \mathcal{C}} \left( F_{1,i}^{\text{clean}} - F_{1,i}^{\text{damaged}} \right)$ | ↓ | `cln` |
| 8 | Covered-Word Recall | `rcov` | $R^{\text{cov}}_i = \dfrac{\lvert \hat W_i \cap W^{\text{cov}}_i \rvert}{\lvert W^{\text{cov}}_i \rvert}$, with $W^{\text{cov}}_i = W_i \setminus W^{\text{vis}}_i$ | ↑ | `main` |
| 9 | Loop Rate | `loop` | $\rho_{\text{loop}} = \dfrac{1}{N} \sum_i \mathbb{1}\left[\, n_i \ge 2048 \;\lor\; \max_g c_i(g) \ge 3 \,\right]$ | ↓ | `main` |
| 10 | Efficiency | `thru` | $\Theta = \dfrac{N}{T_{\text{wall}}}$, pages per second over the full batched run | ↑ | `main` |

- **Splits** (`splits/*.csv`): `main` = 2,250 pages (25%: 1,500 text-region + 750 non-text-region occlusion, contains the first 1,000-page sample); `cln` ($\mathcal{C}$) = 500 pages of `main`, stratified by region × occlusion type, also run on the clean original; `lat` ($\mathcal{L}$) = 100 pages of `main`, same stratification.
- **Covered words**: $W^{\text{vis}}_i$ is OPRB's occluded-page annotation (`annots/`), which is always an in-order subsequence of the GT, so $W^{\text{cov}}_i$ is exactly the words that annotation drops. Pages with $W^{\text{cov}}_i = \varnothing$ are skipped. Matching is position-free: a covered word also counts when the model emits the same word elsewhere on the page.
- **Loop Rate**: $n_i$ is the number of generated tokens (VLMs) and $c_i(g)$ the count of word 8-gram $g$ in the prediction.
- **Order**: the GT word order follows DocBank, so CER/WER penalize multi-column reading order; $P$, $R$, $F_1$ and $R^{\text{cov}}$ do not.
- **Starter notebook fix**: OPRB GT rows have 10 tab fields; the notebook required 11 and read every reference as empty.

## Findings

- **Box collapse** (`box`, diagnostic, not one of the ten): share of pages whose output is only box coordinates, e.g. `(10,10),(990,987)`. Qwen2-VL-2B does this on 1,924 of 2,250 damaged pages (text 1,235/1,500, non-text 689/750); Qwen2.5-VL-3B does not. Same output under transformers on the Mac, so not a vLLM artifact; a plain prompt ("Read all the text in the image.") fixed 1 of 4 test pages (`scripts/boxab.py`), so the locked prompt is kept.
