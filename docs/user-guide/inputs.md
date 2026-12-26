# Building requests

`xains` never computes attributions or counterfactuals. You run the explainer, then pass its
output to `xains` as plain data in a {class}`~xains.TabularExplanationRequest`, or in an
{class}`~xains.ImageExplanationRequest` for an image.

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

## Segment attribution for images

A saliency map, such as one from Grad-CAM, is a feature-importance explanation whose features
are the pixels of an image. A narrative cannot name pixels, so
{func}`~xains.integrations.from_saliency_map` also takes named segments. It averages the map
over each segment and emits one {class}`~xains.RegionContribution` per segment. Together they
are the image's segment attribution table (SAT) {cite:p}`hinns2025aggregating`, a
feature-importance explanation with the segments as features.

Compute the map and the segments upstream. Any saliency method works, and so does any source of
segments, as long as each segment has a name. The paper uses
[DINO-X](https://arxiv.org/abs/2411.14347), an open-set model. It looks for the names it is
given, or finds and names the objects itself when it is given none. The segments in the
{doc}`tutorial <../tutorials/generated/segment_attribution_narratives>` are from an LLM.

The example assumes a 2-D map `saliency` for the predicted class, a mask of the same shape for
each segment, and an LLM provider `llm`. Maps and masks can be NumPy arrays or PyTorch tensors.

```python
from xains.integrations import from_saliency_map
from xains.prompts import SegmentAttributionImagePromptTemplate

image_schema = xains.DatasetSchema(
    modality=xains.Modality.IMAGE,
    name="photos",
    description="Photos of one object each.",
    target=xains.TargetSchema(
        name="object",
        description="The object in the photo.",
        classes={0: "golf ball", 1: "parachute"},
    ),
    image_spec=xains.ImageSpec(height=224, width=224),
)
request = from_saliency_map(
    saliency,
    {"ball": ball_mask, "grass around the ball": grass_mask},
    xains.Prediction(predicted_class=0),
    "golf.png",
)
explainer = xains.Explainer(
    schema=image_schema,
    generator=xains.LLMNarrativeGenerator(
        prompt_template=SegmentAttributionImagePromptTemplate(), llm=llm
    ),
    judge_llm=llm,
)
result = explainer.explain(request)
```

The narrative is graded like a tabular one, see {doc}`grading`.

- The LLM does not see the image. A segment's name is all it learns about the segment, so
  `"grass around the ball"` works better than `"segment 2"`.
- Each segment needs a name of its own. When a model finds two objects with the same name, join
  their masks with `mask_a | mask_b` or tell the names apart, as in `"left ball"`. Otherwise the
  mapping keeps only the last mask.
- The nonzero pixels of a mask belong to the segment, so threshold a soft mask first. A label
  map becomes masks with `{name: label_map == label for label, name in label_names.items()}`.
  Leave out the labels that do not occur in it, because a mask without pixels raises an error.
- Keep the signs of the map, so that segments that count against the prediction get a negative
  mean. The paper takes the absolute value of each mean, which ranks the segments the same way.

### Show the narrative

{func}`~xains.render_narrative` returns a view that Jupyter shows when it is the last line of a
cell. The narrative is always there, the image and the saliency map only when you pass them.
Here `photo` is the image as a Pillow image. Colouring the map needs the `image` extra.

```python
xains.render_narrative(result.text)
xains.render_narrative(result.text, image=photo, saliency=saliency)
```

For a page or a figure of your own, take the parts of the view:

```python
view = xains.render_narrative(result.text, image=photo, saliency=saliency)
view.text  # the narrative
view.saliency.save("map.png")  # the coloured map, a Pillow image like view.image
view.html  # the whole view as HTML, with the pictures inside
```
