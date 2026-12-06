"""Shared model boundary for the prediction experiments.

Importing this module does not import SAP, load weights, or download anything.
Creating a model loads the selected backend and may download its checkpoint.

Example::

    model = create_model("classification", max_context_size=2048, bagging=1)
    model.fit(X_context, y_context)
    predictions = model.predict(X_query)
    probabilities = model.predict_proba(X_query)
    # Probability column j corresponds to model.classes_[j].

Add a separate adapter and factory branch when a future backend needs a different model; 
changing a checkpoint alone does not make a different model architecture compatible with SAP RPT 1-OSS.
"""

from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

import numpy as np
import pandas as pd


TaskType = Literal["classification", "regression"]


@dataclass(frozen=True)
class ModelConfig:
    """Defaults match the SAP implementation currently bundled in this repo.

    The checkpoint is a filename in SAP/sap-rpt-1-oss, as supported by its SDK.
    The SDK does not expose a repository revision argument. Archive the actual
    weights and environment separately when exact reproducibility is required.
    """

    backend: str = "sap_rpt_oss"
    checkpoint: str = "2025-11-04_sap-rpt-one-oss.pt"
    max_context_size: int = 8192
    bagging: int | Literal["auto"] = 8
    test_chunk_size: int = 1000
    drop_constant_columns: bool = True
    seed: int = 42

    def __post_init__(self):
        for name in ("max_context_size", "test_chunk_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        
        if self.bagging != "auto" and (
            type(self.bagging) is not int or self.bagging <= 0
        ):
            raise ValueError("bagging must be a positive integer or 'auto'.")
        
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32).")


DEFAULT_CONFIG = ModelConfig()


class SapRptAdapter:
    """A wrapper around the SAP RPT model.
    
    Gives all prediction scripts the same interface.
    
    It handles:
    - Model creation: selects the SAP classifier or regressor and applies settings 
    such as checkpoint, context size, bagging, and seed.
    - Prediction calls: forwards fit(), predict(), and predict_proba() to SAP RPT.
    - Output validation: checks that predictions contain one result per row and that probability columns match classes_.
    - Experiment metadata: model name, version, and settings in a JSON-serializable dictionary.
    """

    def __init__(self, task_type: TaskType, config: ModelConfig):
        if task_type not in ("classification", "regression"):
            raise ValueError(f"Unsupported task_type: {task_type!r}")
        if config.backend != "sap_rpt_oss":
            raise ValueError(f"Unsupported backend: {config.backend!r}")

        from sap_rpt_oss import SAP_RPT_OSS_Classifier, SAP_RPT_OSS_Regressor

        self.task_type = task_type
        self.config = config
        estimator = (
            SAP_RPT_OSS_Classifier
            if task_type == "classification"
            else SAP_RPT_OSS_Regressor
        )
        self._model = estimator(
            checkpoint=config.checkpoint,
            max_context_size=config.max_context_size,
            bagging=config.bagging,
            test_chunk_size=config.test_chunk_size,
            drop_constant_columns=config.drop_constant_columns,
        )
        self._model.seed = config.seed
        self._model.tokenizer.random_seed = config.seed

    @property
    def max_context_size(self) -> int:
        return self.config.max_context_size

    @property
    def classes_(self) -> np.ndarray:
        """Class labels in probability-column order; available after fitting."""
        if self.task_type != "classification":
            raise AttributeError("Regression models do not expose classes_.")
        return np.asarray(self._model.classes_)

    def fit(self, X_context, y_context):
        self._model.fit(X_context, y_context)
        return self

    @staticmethod
    def _prepare_query(X_query):
        if len(X_query) == 0:
            raise ValueError("Prediction requires at least one query row.")
        if len(X_query) != 1:
            return X_query
        if isinstance(X_query, pd.DataFrame):
            return pd.concat([X_query, X_query], ignore_index=True)
        return np.concatenate([np.asarray(X_query), np.asarray(X_query)], axis=0)

    def predict(self, X_query) -> np.ndarray:
        """Return shape (n_queries,) for classification or regression."""
        query = self._prepare_query(X_query)
        predictions = np.asarray(self._model.predict(query)).reshape(-1)
        if predictions.shape != (len(query),):
            raise ValueError("Backend must return one prediction per query row.")
        return predictions[:len(X_query)]

    def predict_proba(self, X_query) -> np.ndarray:
        """Return shape (n_queries, n_classes), without reordering classes."""
        if self.task_type != "classification":
            raise TypeError("predict_proba is only supported for classification.")
        query = self._prepare_query(X_query)
        probabilities = np.asarray(self._model.predict_proba(query))
        expected = (len(query), len(self.classes_))
        if probabilities.shape != expected:
            raise ValueError(
                f"Backend probability shape {probabilities.shape} != {expected}."
            )
        return probabilities[:len(X_query)]

    def metadata(self) -> dict:
        """Return JSON-serializable settings for experiment result records."""
        try:
            package_version = version("sap-rpt-oss")
        except PackageNotFoundError:
            package_version = None
        return {
            **asdict(self.config),
            "task_type": self.task_type,
            "package_version": package_version,
            "checkpoint_repository": "SAP/sap-rpt-1-oss",
        }


def create_model(
    task_type: TaskType = "classification",
    config: ModelConfig | None = None,
    **overrides,
) -> SapRptAdapter:
    """Create a backend using shared defaults plus explicit script settings.

    Keyword overrides are ModelConfig fields, e.g. seed=42 or bagging="auto".
    Unknown fields raise TypeError instead of being silently ignored.
    """
    resolved = replace(DEFAULT_CONFIG if config is None else config, **overrides)
    if resolved.backend == "sap_rpt_oss":
        return SapRptAdapter(task_type, resolved)
    raise ValueError(f"Unsupported backend: {resolved.backend!r}")
