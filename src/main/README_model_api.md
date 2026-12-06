# Switching prediction models

[model_api.py](model_api.py) is the shared boundary between the `predict_*.py`
experiments and the model implementation. After migrating a script to this
interface, backend-specific loading and inference belong in the adapter. Feature
preparation, masking, context selection, candidate filtering, and metrics remain
in the experiment script.

Prediction scripts are grouped by target under `src/main/`:

- `events/`: event types, timestamps, attribute presence, and attribute values.
- `objects/`: missing object records, types, attribute presence, and attribute values.
- `relations/`: E2O and O2O endpoint prediction, including candidate ranking and DVIDEO variants.

`model_api.py` stays shared in `src/main/`. Data, constraints, and results stay in
the repository's `Logistics/` and `Manufacturing/` directories.

Run scripts using their new paths or module names from the repository root:

```powershell
python src/main/relations/predict_o2o_grouped.py --domain logistics --prepare-only
python -m src.main.relations.predict_o2o_grouped --domain logistics --prepare-only
```

Event and object scripts use the configuration constants in their source files.
For example, run `python src/main/events/predict_event_type.py` or
`python -m src.main.events.predict_event_type`. Direct script execution also
works with an absolute script path from another working directory; default data
paths resolve from the repository root.

**Current support:** only `backend="sap_rpt_oss"` is implemented. SAP RPT 1.6 and
other backends require additional implementation. All examples explicitly marked
**pseudocode** describe future changes and cannot run as written.

## 1. Use the current shared interface

This example uses the implemented API. Run it from the repository root. SAP dependencies,
checkpoint access, and sufficient inference resources must be available.

```python
import pandas as pd
from src.main.model_api import ModelConfig, create_model

X_context = pd.DataFrame({"weight": [1.0, 1.5, 8.0, 9.0]})
y_context = pd.Series(["small", "small", "large", "large"])
X_query = pd.DataFrame({"weight": [2.0]})

config = ModelConfig(max_context_size=2048, bagging=1, seed=42)
model = create_model("classification", config=config)
model.fit(X_context, y_context)

labels = model.predict(X_query)             # Shape: (1,)
probabilities = model.predict_proba(X_query) # Shape: (1, n_classes)
class_labels = model.classes_              # Column j means class_labels[j]
run_metadata = model.metadata()            # JSON-serializable
```

For a numeric target, use `create_model("regression", config=config)` and supply
numeric context labels. Regression supports `predict()`, not `predict_proba()`
or `classes_`.

Importing the module does not load SAP or download weights. Calling
`create_model()` does load the backend and may download its checkpoint. Keep that
call inside the inference branch to preserve prepare-only/build-only modes.

## 2. Migrate existing prediction scripts once

Replace direct SAP imports with:

```python
from src.main.model_api import create_model
```

Replace classifier construction with:

```python
model = create_model(
    "classification",
    max_context_size=MAX_CONTEXT_SIZE,
    bagging=BAGGING,
)
```

Use `"regression"` for regressor construction. Preserve existing variable names
and settings. Calls to `fit`, `predict`, `predict_proba`, `classes_`, and
`max_context_size` can retain their existing structure.

| Script(s) | Additional migration steps |
| --- | --- |
| `predict_obj_type.py`, `predict_o2o.py`, `predict_e2o-old.py` | Replace classifier imports and construction. |
| `predict_e2o.py`, `predict_obj_attr.py` | Replace classifier construction; move SAP dependency error handling around `create_model()`, because the SAP import is now lazy. |
| `predict_obj.py` | Replace both classifier and regressor construction. Replace `predict_safe` and `predict_proba_safe` calls with adapter methods, then remove those helpers and `_query_for_single_row` if unused. |
| `predict_obj_attr_value.py`, `predict_event_attr_value.py` | Replace the body of `make_model(task_type)` with the shared factory call below. In the event script, replace query duplication and prediction slicing with `model.predict(X_query)`. |
| `predict_obj_attr_value_dynamic.py` | After migrating its base script, remove `SingleRowSafeModel`, `ORIGINAL_MAKE_MODEL`, the local `make_model`, and the assignment `base.make_model = make_model`. Other dynamic behavior stays in place. |
| `predict_o2o_new.py`, `predict_o2o_new_grouped.py` | Pass `seed` and `test_chunk_size` to the factory as below; remove direct writes to `model.seed` and `model.tokenizer.random_seed`. |

Attribute-value factory:

```python
def make_model(task_type):
    return create_model(
        task_type,
        max_context_size=MAX_CONTEXT_SIZE,
        bagging=BAGGING,
    )
```

Newer O2O construction:

```python
model = create_model(
    "classification",
    max_context_size=args.max_context_size,
    bagging=args.bagging,
    test_chunk_size=args.query_batch_size,
    seed=args.seed,
)
```

The adapter already protects single-row queries and returns consistent shapes.
It does not expose the SAP tokenizer as part of the shared interface.

## 3. Choose the kind of model change

| Change | Required work |
| --- | --- |
| Different inference settings for current SAP RPT OSS | Change `ModelConfig`, shared defaults, or explicit factory arguments. |
| A compatible checkpoint supported by the current SAP SDK | Change `checkpoint` after verifying architecture and SDK compatibility. |
| A different SDK, architecture, or hosted API, including SAP RPT 1.6 | Implement another adapter, extend configuration, and add a factory branch. |

Configuration precedence is: explicit factory keyword arguments override the
supplied `config`; if no config is supplied, they override `DEFAULT_CONFIG`.
Changing shared defaults therefore does not override settings explicitly passed
by individual scripts.

The current `checkpoint` field is a filename fetched from `SAP/sap-rpt-1-oss`.
It is not a general model identifier or an arbitrary local checkpoint path.
Setting it to `"sap-rpt-1.6"` does not switch to SAP RPT 1.6.

## 4. Implement a new adapter

Keep these contracts stable:

| Member | Contract |
| --- | --- |
| `fit(X_context, y_context)` | Replace previous fitted context/state and return `self`. For in-context models this need not train weights. |
| `predict(X_query)` | Return one label or numeric value per row as an array of shape `(n_queries,)`, preserving row order. |
| `predict_proba(X_query)` | For supported classification tasks, return `(n_queries, n_classes)`. |
| `classes_` | Fitted labels in the exact order of probability columns. Preserve label types. |
| `max_context_size` | Expose the effective context limit used by the adapter. |
| `metadata()` | Return JSON-serializable effective settings and model identity, excluding credentials. |

**Pseudocode:** the client and helper functions below are placeholders, not SAP
SDK methods. Replace them using the chosen backend's documented API.

```python
class NewBackendAdapter:
    def __init__(self, task_type, config):
        self.task_type = task_type
        self.config = config
        self.client = initialize_backend(config)  # Lazy dependency loading
        self.max_context_size = determine_effective_context_limit(config)
        validate_supported_settings(config)       # Reject unsupported options
        self.context = None

    def fit(self, X_context, y_context):
        validate_context(X_context, y_context, self.max_context_size)
        self.context = copy_context(X_context, y_context)
        if self.task_type == "classification":
            self.classes_ = establish_class_order(y_context)
        clear_cached_predictions()
        return self

    def _infer(self, X_query):
        require_fitted_context(self.context)
        validate_query_schema_and_nonempty_rows(X_query)
        request = encode_context_and_queries(self.context, X_query)
        response = self.client.infer(request)
        return restore_original_query_order(response)

    def predict(self, X_query):
        result = self._infer(X_query)
        return extract_predictions(result)  # Shape (len(X_query),)

    def predict_proba(self, X_query):
        require_classification_with_full_probabilities(self.task_type)
        result = self._infer(X_query)
        return align_probability_columns(result, self.classes_)

    def metadata(self):
        return describe_effective_settings_and_model(self.config, self.client)
```

Do not treat a top-k score list as a full probability distribution by filling
missing classes with zeros or renormalizing it. If full probabilities are
unavailable, fail explicitly for experiments requiring them, or deliberately
revise those experiments and document the changed evaluation semantics.

If `predict()` and `predict_proba()` need the same expensive remote response,
consider caching it. Invalidate the cache on every `fit()` and every changed
query; otherwise results can accidentally refer to a previous context.

## 5. Example: SAP RPT 1.6 through an API

SAP's official samples describe SAP RPT 1.6 access through an SAP AI Core
deployment with an extended-plan service instance. Its documented prediction
API accepts context/query data and target configuration. See the
[official sample repository](https://github.com/SAP-samples/sap-rpt-samples) and
[SAP RPT API documentation](https://sap.github.io/ai-sdk/docs/js/tabular-ai/rpt).
The latter includes JavaScript examples; use the request/schema guidance and
appropriate Python samples when implementing this Python adapter.

Implementation steps:

1. Configure access to the deployed service and authentication outside source
   code. Load credentials through the deployment environment or SDK configuration.
2. Add a `SapRptApiAdapter` following the contract above. Its `fit()` can store
   context locally; inference sends context plus query rows to the service.
3. Translate feature types, missing values, target placeholders, and row IDs into
   the documented request schema. Preserve query order when decoding results.
4. Confirm that the service can return the probabilities needed by O2O/E2O
   ranking and preserve the fitted candidate labels.
5. Extend configuration with API model/deployment settings. Separate OSS-only
   settings such as checkpoint filenames and bagging from API settings. Map
   supported settings explicitly and reject unsupported explicit options.
6. Add the factory branch and select the API backend centrally.

**Pseudocode for a future configuration/factory design:** neither `ApiConfig` nor
`SapRptApiAdapter` exists in the current module. The current factory accepts only
`ModelConfig`; adopting this design also requires changing its signature and
return type to support both adapter types, ideally via a shared `Protocol`.

```python
@dataclass(frozen=True)
class ApiConfig:
    backend: str = "sap_rpt_api"
    model_name: str = "sap-rpt-1.6"
    deployment_id: str = "YOUR_DEPLOYMENT_ID"
    # Add documented API settings; keep credentials outside this object.

DEFAULT_CONFIG = ApiConfig()

def create_model(task_type="classification", config=None, **overrides):
    selected = DEFAULT_CONFIG if config is None else config
    resolved = apply_and_validate_backend_specific_overrides(selected, overrides)
    if resolved.backend == "sap_rpt_oss":
        return SapRptAdapter(task_type, resolved)
    if resolved.backend == "sap_rpt_api":
        return SapRptApiAdapter(task_type, resolved)
    raise ValueError("Unsupported backend")
```

After implementing that extension, callers using shared defaults can keep:

```python
model = create_model("classification")
model.fit(X_context, y_context)
y_pred = model.predict(X_query)
```

Scripts that explicitly pass OSS-only options must first remove or migrate those
arguments. A central backend change alone cannot make incompatible options valid.
Keep the OSS adapter available so earlier experiments can still be reproduced.

## 6. Verify before switching experiments

- Check classification and regression separately, including a single query row
  and batches. Check repeated `fit()` calls replace the previous context.
- Confirm query order and exact alignment between probability columns and
  `classes_`; test O2O candidate coverage and E2O positive-class selection.
- Check effective context limits, batching, missing values, and feature types.
  Preserve the grouped O2O guarantee that required candidates remain represented.
- Ensure prepare-only/build-only modes do not create clients or load checkpoints.
- Run a small real inference example against the new backend. Fake-client checks
  can validate the adapter contract but cannot establish SDK/service compatibility.
- Compare models using the same masks, context rows, query rows, and evaluation
  logic. Predictions need not match, but any changed experimental settings should
  be recorded.

Save `model.metadata()` alongside results. Record model/checkpoint identity,
package or API version, effective settings, and deployment identity where
applicable. The current OSS SDK does not expose a repository revision parameter,
so its checkpoint filename alone does not guarantee identical future weights;
archive weights and the environment when exact reproducibility is required.
