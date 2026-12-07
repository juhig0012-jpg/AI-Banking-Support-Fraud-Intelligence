from generate_data import FRAUD_RESOLUTION, QUERY_TEMPLATES, RESOLUTIONS, resolution_for


def test_every_category_has_a_resolution():
    assert set(RESOLUTIONS) == set(QUERY_TEMPLATES)


def test_confirmed_fraud_gets_fraud_resolution():
    assert resolution_for("Fraud Alert", 1) == FRAUD_RESOLUTION
    assert resolution_for("Fund Transfer", 1) == FRAUD_RESOLUTION


def test_non_fraud_uses_category_resolution():
    assert resolution_for("Loan Services", 0) == RESOLUTIONS["Loan Services"]
