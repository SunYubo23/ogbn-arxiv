# Reproduce the official ogbn-arxiv scores

Run the following commands from the repository root. The scorer runs on CPU. It was tested on Windows with Python 3.12.11, OGB 1.3.6, PyTorch 2.8.0, NumPy 2.3.5, pandas 2.3.2 and scikit-learn 1.7.2.

```sh
python -m pip install -r requirements.txt
python prepare_data.py --restore
python evaluate_ogb.py
```

The final command writes `runs/official_evaluator.csv`. Compare it with the published `results/official_evaluator.csv`. With an existing copy of the Stanford archive, pass `--data path/to/ogbn_arxiv` pointing to the directory containing `raw/` and `split/time/`.

For runs trained locally with `student.py train --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/refit`, evaluate the ten new outputs using the same scorer.

```sh
python evaluate_ogb.py --runs runs/refit --output runs/refit_scores.csv
```

## Inputs

The frozen archive `records/predictions_10seeds.npz` has SHA-256 `51d1bf5a99b3e35a591ac0422115f42069d3580636ebdc008fc39568d2519ef9`. The scorer uses its `student` array. Each row contains 169,343 integer class IDs in official node order, with runs ordered by seed from 0 through 9. Every row was verified against the corresponding training run's saved argmax. Locally trained runs supply the `pred` array from each `student_s{seed}.npz`. The training code takes the argmax of its float32 output before compressing probabilities to float16.

The scorer reads the integer class IDs, publication years, and three time-split ID lists from Stanford's dataset release. It checks that each split contains precisely the IDs implied by its year rule. [OGB dataset documentation](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv)

| Split | Nodes | Years observed |
|---|---:|---|
| Train | 90,941 | 1971–2017 |
| Validation | 29,799 | 2018 |
| Test | 48,603 | 2019–2020 |

## Metric

For each seed and scored split, `ogb.nodeproppred.Evaluator(name="ogbn-arxiv")` receives `y_true` and `y_pred` with shape `(number_of_split_nodes, 1)`. The CSV reports its raw accuracy on the 0–1 scale. Summary rows use the arithmetic mean and sample standard deviation with divisor 9 across ten runs. Validation and test use the same selected checkpoint within each run. [OGB submission protocol](https://ogb.stanford.edu/docs/leader_overview/) · [Experimental rules](https://ogb.stanford.edu/docs/leader_rules/)

| Split | Mean accuracy | Sample SD |
|---|---:|---:|
| Validation | 0.80012081 | 0.00064856 |
| Test | 0.78764480 | 0.00060114 |
