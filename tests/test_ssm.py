import pandas as pd

from analysis.target_predictors.ssm_and_ab.ssm import VisitType, classify_visit, drop_target_returns


def test_returns_are_dropped_and_identification_visits_kept() -> None:
    hits = pd.DataFrame({"subject": [1], "trial": [1], "target": ["icon0"], "time": [500.0]})
    visits = pd.DataFrame({
        "subject": 1, "trial": 1, "target": "icon0",
        "start_time": [100.0, 450.0, 900.0], "end_time": [200.0, 600.0, 1000.0],
        "is_lws": [True, False, False], "num_targets_found_before": [0, 0, 1],
    })
    visits["visit_type"] = visits.apply(lambda row: classify_visit(row, hits), axis=1)

    result = drop_target_returns(visits)

    assert result["visit_type"].tolist() == [VisitType.LWS_BEFORE_ANY_HIT, VisitType.IDENTIFICATION_VISIT]
