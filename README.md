# Machine Unlearning for Low-Resource Languages

Developed by **M. Azib Naeem** (23L-2541).
Final Year Project, FAST-NUCES Lahore. Supervisor: Ms. Namra Absar.

Two questions, in priority order:

1. Can USI(F)R and DNF, published for image classifiers only, be adapted to text?
2. If so, do they hold on low-resource languages (Urdu, Swahili)?

Both methods build a noise matrix shaped like the model's input. Text input is discrete token IDs, so here the noise is injected at the output of the embedding layer, where the representation is continuous. See [text/embed_inject.py](text/embed_inject.py).

## Status

Details, numbers and caveats are in [PROGRESS.md](PROGRESS.md). Short version:

- **Vision (ResNet18 / CIFAR-10):** UNSIR, USI(F)R and DNF reimplemented. Forget accuracy reaches ~0 for every method, but the Adam rows are fine-tune drift (a zero-noise control forgets just as much). The paper's retain accuracies were not reproduced as specified.
- **Text (XLM-R base, SIB-200):** baseline classifier reaches 90.7 test accuracy on English (84.6 Urdu, 77.1 Swahili). Embedding-output noise does not make DNF or USI(F)R forget more than the zero-noise control on English; Urdu and Swahili DNF runs show no consistent direction either.
- **Not done:** native corpora (MasakhaNEWS), retrain-from-scratch reference on text, Relearn Time and feature probe on text, alpha sweep.

The wording is "did not forget beyond the control in this setup", not "cannot work". Single base model per seed, 204-sentence test set, about 100 retain samples per class, one impair and one repair epoch.

## Layout

| Path | Contents |
|---|---|
| `vision/` | CIFAR-10 reimplementation: DNF, USI(F)R, FineTune/NegGrad baselines, Relearn Time probe |
| `text/` | XLM-R baseline, embedding-output noise injection, text unlearning experiments |
| `docs/` | Per-method result notes, code reference, results report |
| `outputs/` | Raw result files and logs |
| `Machine Unlearning.ipynb` | Original UNSIR notebook, patched for modern PyTorch and Windows/CPU |

## Setup

Python 3.12, PyTorch 2.6 with CUDA 12.4 was used (RTX 3080).

```
pip install -r requirements-text.txt
```

For the original UNSIR notebook only:

```
conda env create -f environment.yml
conda activate Unlearning_Env
```

CIFAR-10 is downloaded on first run. SIB-200 is loaded from Hugging Face (`Davlan/sib200`).

## Credit

The UNSIR code and notebook come from [vikram2000b/Fast-Machine-Unlearning](https://github.com/vikram2000b/Fast-Machine-Unlearning) by Vikram Singh Chundawat et al. (this repo is a fork). USI(F)R and DNF are reimplemented from Algorithm 1 of Rizwan et al., because the authors' code link is dead.
