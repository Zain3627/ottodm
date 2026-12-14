# Otto Group Product Classification (ECE5406 Term Project)

This project classifies Otto products into 9 categories from 93 count features. It is the
[Kaggle Otto Group challenge](https://www.kaggle.com/competitions/otto-group-product-classification-challenge), and the metric is multi-class log loss.

## Layout
| Path | Contents |
|---|---|
| `notebooks/01_eda.ipynb` | Data exploration and visualisation |
| `notebooks/02_tsne_features.ipynb` | Preprocessing: 8 t-SNE maps of train+test (16 features) |
| `notebooks/03_single_models.ipynb` | 5 model families (KNN, XGBoost, Random Forest, 5th model, MLP) × ≥5 settings, with training curves, Kaggle scores and diversity analysis |
| `notebooks/04_champion_v1.ipynb` | First stacked champion (level-2 XGBoost + MLP), to be redesigned |
| `src/project/common.py` | Shared code: data, feature views, CV runner with curves, all model builders, Kaggle submit |
| `src/project/features.py` | t-SNE map generation (cached) |
| `scripts/run_family.py` | Trains and submits one family in its own process, by running the notebook's own cells |
| `scripts/build_notebooks.py` | Regenerates notebooks 02 and 03 from source |
| `artifacts/` | Cached OOF and test predictions, training curves, `results.csv` (generated) |
| `submissions/` | Kaggle submission files (generated) |

## Run
```bash
uv sync                                         # Python 3.12, CUDA torch, xgboost, lightgbm, catboost, openTSNE
uv run python -m project.features               # t-SNE maps (~35 min, cached)
for f in KNN XGBoost RandomForest Screen MLP; do uv run python scripts/run_family.py $f; done   # trains + submits
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb                 # fills plots from cache
```
Each family runs in its own process to keep memory low on a 15 GB laptop. Use `--no-submit` to skip the Kaggle upload.
Kaggle needs an API token in `~/.kaggle/access_token`.
