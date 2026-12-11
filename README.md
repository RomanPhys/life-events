# Predicting bank product uptake from transaction sequences

[Русская версия](README.ru.md) (includes low-label runs, synthetic order-sensitivity checks, and full tables)

Pet project on Sber AI Lab's [MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini) dataset: given a customer's transaction history, predict whether they will take up each of four bank products next month. Positives are rare (0.05% to 0.30% of client-months).

I compared LightGBM on 137 aggregate features against a GRU and a Transformer (from scratch and with masked-event pretraining) on 40,000 hash-sampled customers over their last 6 months (15.9M transactions, author fold 0 as test, fold 1 as val, MLM pretraining on train clients only).

Short version: **sequence models did not meaningfully beat LightGBM here**, even though single-run averages initially made it look like they did.

## Results

| Model | ROC-AUC (4 products) | ROC-AUC (3 products, >=100 positives) |
|---|---|---|
| LightGBM, 137 aggregates | 0.791 | 0.790 |
| GRU (3 seeds) | 0.802 +/- 0.009 | 0.779 +/- 0.005 |
| Transformer from scratch (3 seeds) | 0.791 +/- 0.007 | 0.778 +/- 0.003 |
| Transformer + MLM (3 seeds) | 0.802 +/- 0.003 | 0.788 +/- 0.002 |

What paired customer-level bootstrap (1,000 resamples on seed-averaged predictions) actually showed:

- Almost the entire 4-product lead over LightGBM came from one product with only ~25 test positives. On the other three products, the paired 95% CI for pretrained Transformer vs LightGBM is [-0.018, +0.019] (and [-0.011, +0.043] across all four).
- MLM pretraining cut Transformer seed-to-seed std roughly 3x (0.0070 -> 0.0025), and showed a borderline +0.035 lift when only 5% of clients were labeled (95% CI [-0.001, +0.074]). At 100% labels, a 3-seed scratch ensemble matched it (+0.0002, CI [-0.011, +0.010]).
- Plugging frozen MLM embeddings into LightGBM did not help: 0.70 alone, and -0.011 on the 3-product average when added to aggregates.

## Timezone bug in the cutoff

Raw transaction timestamps start at `2020-12-31 21:00:04` and end at `2022-12-31 20:59:56` - Moscow midnight stored in UTC - while monthly target labels follow calendar months. Without shifting timestamps by +3 hours, the first three hours of the target month leak into history.

I caught this after the main runs. Rerunning LightGBM with `--time-shift-hours 3` moved 4-product ROC-AUC by -0.005 (and 3-product by -0.009, right on the edge of significance). Since every model in the table above used the same original cutoff, relative comparisons still hold, but absolute scores are likely slightly inflated. Rerunning the sequence models with the fix is still on the to-do list.

Saved tables and bootstrap logs are in [reports/results.md](reports/results.md), [reports/compare.txt](reports/compare.txt), and [reports/timezone_check.txt](reports/timezone_check.txt).

## Reproducing

The full pipeline is in [notebooks/run_experiments.ipynb](notebooks/run_experiments.ipynb) (~3 hours on a Colab GPU). To run tests and the corrected LightGBM baseline locally:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
python -m src.inspect_mbd --download --root data/mbd
python -m src.prepare --raw data/mbd --out prepared/mbd --max-clients 40000 --last-months 6 --time-shift-hours 3
python -m src.gbm --data prepared/mbd --name gbm
```
