import unittest

from fastapi.testclient import TestClient

from app.main import app

VALID_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 844.2,
}


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_predict_valid(self):
        resp = self.client.post("/predict", json=VALID_CUSTOMER)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(
            set(body),
            {"churn_prediction", "churn_label", "churn_probability", "risk_level"},
        )
        self.assertIn(body["churn_prediction"], (0, 1))
        self.assertEqual(
            body["churn_label"], "Yes" if body["churn_prediction"] == 1 else "No"
        )
        self.assertGreaterEqual(body["churn_probability"], 0)
        self.assertLessEqual(body["churn_probability"], 1)
        self.assertIn(body["risk_level"], ("Low", "Medium", "High"))

    def test_predict_tenure_string_rejected(self):
        payload = {**VALID_CUSTOMER, "tenure": "12"}
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 422)
        fields = [err["loc"][-1] for err in resp.json()["detail"]]
        self.assertIn("tenure", fields)

    def test_predict_unknown_category_rejected(self):
        payload = {**VALID_CUSTOMER, "InternetService": "Satellite"}
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 422)
        fields = [err["loc"][-1] for err in resp.json()["detail"]]
        self.assertIn("InternetService", fields)

    def test_predict_missing_field_rejected(self):
        payload = dict(VALID_CUSTOMER)
        del payload["Contract"]
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_get_predict_not_allowed(self):
        resp = self.client.get("/predict")
        self.assertEqual(resp.status_code, 405)


if __name__ == "__main__":
    unittest.main()
