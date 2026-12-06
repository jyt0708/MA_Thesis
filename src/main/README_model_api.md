# Changing the prediction model

All prediction scripts in `events/`, `objects/`, and `relations/` use
[model_api.py](model_api.py). Make model changes there first. Currently, only
SAP RPT OSS is implemented.

## 1. Switching to a compatible SAP RPT checkpoint

If a newer checkpoint works with the existing SAP RPT package:

1. Install the package version required by that checkpoint.
2. In `model_api.py`, change the `checkpoint` default in `ModelConfig` to the new checkpoint filename.
3. Run a small prediction to check that it loads and returns valid results.

The current filename is `2025-11-04_sap-rpt-one-oss.pt`. This setting selects a
file from `SAP/sap-rpt-1-oss` on Hugging Face; it is not a general model name or
local file path. A model with a different API or architecture needs the steps below.

## 2. Switching to a different model or API

An **adapter** translates the new model's API into the methods the prediction
scripts already use. Follow these steps in `model_api.py`:

1. **Add an adapter**, using `SapRptAdapter` as a reference. Put the new model's loading and prediction code inside it.
2. **Update `ModelConfig`** with the settings the new model needs. Load API credentials from the environment, if required.
3. **Update `create_model()`** to recognize the new backend name and return its adapter; update its return type too.
4. **Select the new backend** through the `ModelConfig.backend` default used by `DEFAULT_CONFIG`.
5. **Check script-specific options.** Scripts pass settings such as `bagging`, `max_context_size`, and `seed`. Map these to supported settings or update the calls; explicit arguments override shared defaults.

Keep this interface consistent:

| Method or property | What the scripts expect |
|---|---|
| `fit(X, y)` | Set the training data or context; return the adapter itself |
| `predict(X)` | One label or number per input row, in the same order |
| `predict_proba(X)` | For classification, one probability per row and class |
| `classes_` | Class labels in the same order as the probability columns |
| `max_context_size` | The effective maximum number of context rows |
| `metadata()` | Model name, version, and settings in a JSON-serializable dictionary |

Regression needs `fit()` and `predict()`; classification experiments also use
probabilities and class labels. If the new model cannot provide these outputs,
the affected experiments need changes as well. Keep model loading inside the
adapter's initialization so importing scripts and using prepare-only mode do not load weights.

## 3. Check before running all experiments

- Try a small classification example and a regression example, including a single query row.
- Check that prediction order and probability columns match the input rows and `classes_`.
- For grouped O2O prediction, check the new model's class and context limits against `MAX_TARGET_CLASSES` in [predict_o2o_grouped.py](relations/predict_o2o_grouped.py).
- Compare models using the same data and masks, and save the model version and settings with the results.

Keep the existing SAP adapter available so earlier experiments can still be reproduced.
