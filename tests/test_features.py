import pandas as pd

from churn.features import FEATURES, build_preprocessor, clean


def _raw(total):
    return pd.DataFrame([{
        "customerID": "x", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 0, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check", "MonthlyCharges": 20.0, "TotalCharges": total, "Churn": "No",
    }])


def test_blank_total_charges_become_zero_for_new_customers():
    df = clean(_raw(" "))
    assert df["TotalCharges"].iloc[0] == 0.0
    assert df["SeniorCitizen"].iloc[0] == "No"


def test_numeric_string_total_charges_parsed():
    assert clean(_raw("123.4"))["TotalCharges"].iloc[0] == 123.4


def test_preprocessor_handles_unknown_category():
    train = clean(pd.concat([_raw("10"), _raw("20")]))[FEATURES]
    prep = build_preprocessor().fit(train)
    other = train.copy()
    other["PaymentMethod"] = "Crypto"
    out = prep.transform(other)
    assert out.shape[0] == 2
