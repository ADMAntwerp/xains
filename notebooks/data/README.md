# German Credit sample

`german_credit_sample.csv` holds 30 rows of the Statlog (German Credit Data) dataset. The
three notebooks in `notebooks/` use it.

## Source and license

Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5NC77

The dataset is licensed under the Creative Commons Attribution 4.0 International license
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The rows were obtained through the
OpenML copy of the dataset, [`credit-g`](https://www.openml.org/d/31) (version 1).

## How the sample was made

`scripts/generate_german_credit_sample.py` made the file:

1. It downloads `credit-g` version 1 from OpenML with scikit-learn's `fetch_openml`.
2. It recodes the target `class` from `good` and `bad` to `0` and `1`.
3. It draws 30 rows with `DataFrame.sample(n=30, random_state=42)`.

The 20 feature columns keep their OpenML names and values. Nothing else was changed. Running
the script again reproduces the file.
