"""Distribution-free finite-sample guarantees for clinical triage."""

from .escalation import (
    Route,
    evaluate_routing,
    route_sets,
    route_softmax,
    tune_softmax_threshold,
)
from .predictors import (
    ConformalRiskController,
    DomainClassifierRatio,
    MondrianConformalPredictor,
    SplitConformalPredictor,
    WeightedMondrianConformalPredictor,
    WeightedShiftConformalPredictor,
)
from .quantiles import (
    beta_coverage_params,
    conformal_quantile,
    conformal_rank,
    min_calibration_size,
    weighted_conformal_quantile,
)
from .scores import (
    ScoreFunction,
    UnderTriageLoss,
    aps_scores,
    lac_scores,
    raps_scores,
    select_raps_hyperparameters,
)

__all__ = [
    "ConformalRiskController",
    "DomainClassifierRatio",
    "MondrianConformalPredictor",
    "Route",
    "ScoreFunction",
    "SplitConformalPredictor",
    "UnderTriageLoss",
    "WeightedMondrianConformalPredictor",
    "WeightedShiftConformalPredictor",
    "aps_scores",
    "beta_coverage_params",
    "conformal_quantile",
    "conformal_rank",
    "evaluate_routing",
    "lac_scores",
    "min_calibration_size",
    "raps_scores",
    "route_sets",
    "route_softmax",
    "select_raps_hyperparameters",
    "tune_softmax_threshold",
    "weighted_conformal_quantile",
]
