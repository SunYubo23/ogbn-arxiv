# Retrieval KD (SimTeG+TAPE) on ogbn-arxiv

A student classifies papers from their titles, abstracts, graph features, citation edges and training-label features. During training it also learns from six graph teachers. Their soft targets combine byline and citation evidence with votes from similar training papers. Prediction uses one student and requires neither the teachers nor a retrieval index. The [technical report](report/technical-report.pdf) describes the model.

| Official time split | Mean accuracy | Sample SD |
|---|---:|---:|
| Validation | 0.80012081 | 0.00064856 |
| Test | 0.78764480 | 0.00060114 |

These scores use OGB 1.3.6 and student seeds 0–9, conditional on one shared set of upstream predictions. The final recipe won the validation comparison within the student-only deployment group. Earlier rounds evaluated the same public test split. The [selection and parameter disclosure](TUNING.md) gives the prior test history, separate deployment groups and actual searches.

The [selection record](records/validation_selection.json) names a winner in each deployment group. The [pre-scoring manifest](records/frozen_selection.json) identifies the historical prediction files by hash. Its selection applies within each group.

## Reproduce the reported scores

Use Python 3.12 and the packages in `requirements.txt`. Install a CUDA-enabled PyTorch 2.8.0 build for GPU training. Run the commands from the repository root. The graph and original titles and abstracts are retrieved from Stanford and checked against the input hashes.

```sh
python -m pip install -r requirements.txt
python prepare_data.py --restore
python evaluate_ogb.py
```

The included ten sets of class predictions reproduce the reported scores exactly. The [per-seed results](results/official_evaluator.csv) and [evaluation instructions](EVALUATION.md) give the split checks and standard-deviation convention.

## Run the student and refit it

```sh
python student.py predict --device cpu --out runs/seed0_cpu.npz
python student.py train --device cuda --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/refit
python evaluate_ogb.py --runs runs/refit --output runs/refit_scores.csv
```

The first command rebuilds features from the graph and text and loads the released seed-0 checkpoint. Its CPU predictions matched the original GPU predictions on 169,342 of 169,343 nodes. A fresh fit starts from random initialization and the archived soft targets. A verification refit with seed 0 reached 0.800832 validation accuracy, compared with 0.800161 in its archived run. Floating-point kernels and optimization can change the selected epoch. The published scores are from the original ten runs.

To regenerate all 78,402 soft targets from the archived graph predictions and the byline matrix, run:

```sh
python build_targets.py --device cuda --output runs/rebuilt_targets.npz
python student.py train --device cuda --targets runs/rebuilt_targets.npz --seeds 0 --output runs/from_rebuilt
```

## Refit the upstream graph teachers

These steps begin with the feature releases of SimTeG and TAPE. The fetchers verify SHA-256 for the four text embedding matrices, the ranked GPT class candidates and the six TAPE score files. The first two commands need Internet access. The graph fits require a CUDA GPU.

```sh
python teacher_training/fetch_simteg_views.py
python teacher_training/tape_download.py --files ta_s0.pred ta_s1.pred ta_s2.pred explanation_s0.pred explanation_s1.pred explanation_s2.pred
python teacher_training/train_teachers.py
python build_targets.py --upstream runs/rebuilt_upstream --device cuda --output runs/refit_teacher_targets.npz
python student.py train --device cuda --targets runs/refit_teacher_targets.npz --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/full_refit
python evaluate_ogb.py --runs runs/full_refit --output runs/full_refit_scores.csv
```

To regenerate the paper–author matrix, install `pyarrow`, then run the following command. The extractor uses only titles and parsed bylines from a pinned public metadata snapshot. To use the new matrix, pass `--authors runs/bylines/paper_author.npz` to the graph-training driver.

```sh
python -m pip install pyarrow
python teacher_training/author_data.py --data data/ogbn_arxiv --titles data/titleabs.tsv.gz --output runs/bylines
```

The graph-training driver checks the feature hashes, trains three four-view teachers, distils their mean logits into three compact teachers, and exports the six probability matrices for byline and citation calibration. [Original graph fit records](results/teachers) · [SimTeG code](https://github.com/vermouthdky/SimTeG) · [SimTeG feature release](https://huggingface.co/datasets/vermouthdky/SimTeG) · [TAPE code and inputs](https://github.com/XiaoxinHe/TAPE) · [arXiv byline source](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/tree/35d1d5bda841526d7a0ec6e886cec5d64ec80680)

All six graph heads were refitted from the checksummed feature releases during verification. Fresh validation accuracies ranged from 0.78251 to 0.78630, with absolute differences of at most 0.00034 from their corresponding original runs. Rebuilding targets from the six archived outputs reproduced all 3,136,080 float32 probabilities exactly.

## Resources and scope

The local experiments used one GeForce RTX 3080 with 10 GB. One deployed student has 1,113,112 parameters. The six distinct local teacher heads and one student together have 2,721,400 parameters. Fixed PCA transforms and external feature producers are disclosed separately. The verified local count does not establish the total parameter count of the external language models. The original student fits averaged 27.38 seconds after preprocessing, with peak allocated GPU memory of 391.12 MiB. Language-model feature generation, graph teachers, retrieval and selection incur additional costs. [Per-seed training measurements](records/training_cost.csv)
