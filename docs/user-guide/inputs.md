# Building requests

`xains` never computes attributions or counterfactuals. You run the explainer, then pass its
output to `xains` as plain data in a {class}`~xains.TabularExplanationRequest`.

The code on this page is not executed when the documentation is built. It assumes a fitted
binary classifier `model` with classes 0 and 1, a pandas DataFrame `X` of the features the
model takes and their labels `y`, the position `i` of the instance to explain, and a
{class}`~xains.DatasetSchema` that describes the columns of `X`.

## Sign convention

The judge records the direction a narrative claims for each feature relative to the
predicted class: `+1` when the narrative says the feature makes the predicted class more
likely. {func}`~xains.sign_faithfulness` compares that direction with the sign of the
attribution, so pass attributions for the predicted class. A positive value must push the
model toward the class it predicted.

## Feature importance

{func}`~xains.integrations.from_feature_importance` builds a request from the instance's
feature values and a mapping from feature name to a signed score. It accepts any signed
per-feature scalar and emits one {class}`~xains.TabularContribution` per entry, in the
mapping's order, with the value taken from `features`. Features without a score stay in
`features` but get no contribution. It raises `ValueError` for an empty mapping, a name that
is not in `features` or a value that is not finite.

The examples below share this setup:

```python
import xains
from xains.integrations import from_feature_importance

proba = model.predict_proba(X.iloc[[i]])[0]
predicted = int(proba.argmax())
prediction = xains.Prediction(
    predicted_class=predicted,
    probabilities={c: float(p) for c, p in enumerate(proba)},
)
features = X.iloc[i].to_dict()  # pandas returns plain Python values
```

### SHAP values

```python
import shap

values = shap.TreeExplainer(model)(X.iloc[[i]]).values[0]
if values.ndim == 2:  # one column per class: keep the predicted class
    values = values[:, predicted]
elif predicted == 0:  # a single output for class 1: flip it toward class 0
    values = -values
importances = dict(zip(X.columns, values.tolist(), strict=True))
request = from_feature_importance(features, importances, prediction)
```

### LIME weights

Use `as_map()`, which keys the weights by column index. `as_list()` names discretized
conditions such as `age <= 30.00`, which are not feature names in the schema. LIME weights
only the `num_features` it is asked for, 10 by default.

```python
from lime.lime_tabular import LimeTabularExplainer

lime_explainer = LimeTabularExplainer(
    X.to_numpy(), feature_names=list(X.columns), mode="classification"
)
explanation = lime_explainer.explain_instance(
    X.iloc[i].to_numpy(), model.predict_proba, labels=(predicted,)
)
importances = {X.columns[j]: weight for j, weight in explanation.as_map()[predicted]}
request = from_feature_importance(features, importances, prediction)
```

### Permutation importance and other scores

Any mapping from feature name to a number works, for example scikit-learn's permutation
importance. Global scores like this one, or `feature_importances_`, are the same for every
instance and are not signed toward a class, so {func}`~xains.sign_faithfulness` means little
for them. The other metrics still apply.

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X, y, n_repeats=10, random_state=0)
importances = dict(zip(X.columns, result.importances_mean.tolist(), strict=True))
request = from_feature_importance(features, importances, prediction)
```

A hand-written mapping works the same way:

```python
request = from_feature_importance(
    {"debt_to_income": 0.41, "salary": 52000, "age": 29},
    {"debt_to_income": 0.37, "salary": -0.21, "age": -0.12},
    xains.Prediction(predicted_class=1),
)
```

## Counterfactual

A request carries at most one pre-computed counterfactual, a
{class}`~xains.TabularCounterfactual` that may change several features at once
({doc}`ADR 0031 <../decisions/0031-single-counterfactual-per-request>`).
Methods such as DiCE can return several counterfactuals for one instance. Choose one, or
build one request per counterfactual and grade each.

The example below takes one row of DiCE output. `df` is the training data with the outcome
column `"class"`, `numeric_cols` lists its continuous columns, and `pipeline` is the fitted
model that DiCE queries.

```python
import dice_ml


def to_python(value):
    """Turn a NumPy or pandas scalar into a plain Python value."""
    if isinstance(value, str):
        return value
    number = float(value)
    return int(number) if number.is_integer() else number


data = dice_ml.Data(dataframe=df, continuous_features=numeric_cols, outcome_name="class")
dice = dice_ml.Dice(data, dice_ml.Model(model=pipeline, backend="sklearn"), method="random")
query = df.drop(columns="class").iloc[[i]]
predicted = int(pipeline.predict(query)[0])
desired = 1 - predicted  # ask for the other class
result = dice.generate_counterfactuals(query, total_CFs=3, desired_class=desired)
cf_row = result.cf_examples_list[0].final_cfs_df.iloc[0]  # one row per counterfactual

counterfactual = xains.TabularCounterfactual(
    predicted_class=desired,
    features={c: to_python(cf_row[c]) for c in query.columns},
    method="DiCE",
)
request = xains.TabularExplanationRequest(
    features={c: to_python(query.iloc[0][c]) for c in query.columns},
    prediction=xains.Prediction(predicted_class=predicted),
    counterfactual=counterfactual,
)
```

How the counterfactual is read:

- `predicted_class` is the class the model predicts for the counterfactual.
  {meth}`Explainer.explain() <xains.Explainer.explain>` warns when it equals the factual
  prediction, because then the counterfactual does not change the outcome.
- `features` holds all the counterfactual's values or only the changed ones. The changed
  features are the keys whose value differs from the request's `features`, and every key must
  exist there. When `changed_features` is set, the names it lists count as changed without a
  comparison.
- For categorical features, use the category labels listed in the schema. The judge maps the
  narrative's wording onto those labels.
- `contributions` may be empty in `"counterfactual"` mode. For a narrative that covers both
  attributions and the counterfactual, pass both, for example with
  `from_feature_importance(features, importances, prediction, counterfactual=counterfactual)`.

## Plain Python values

The numeric checks in {func}`~xains.value_faithfulness` and
{func}`~xains.metrics.change_fidelity` compare values only when they are Python `int` or
`float`. `numpy.int64` is neither, so convert NumPy scalars, as `to_python` does above.
`DataFrame.to_dict()`, `Series.to_dict()` and `ndarray.tolist()` already return Python values.
