# Demo Video Script

Length: about 2 to 3 minutes.

## Setup
1. Open Postman and import `demo/persevex_churn.postman_collection.json`.
2. Set the collection variable `base_url` to your live API URL
   (for example `https://persevex-churn-api.onrender.com`).
3. Open the live Streamlit URL in a browser tab.

Note: free Render services sleep. Make the first request once, wait about 30 seconds,
then record.

## Part 1: API in Postman (about 1 minute)
1. Show the `Health check` request. Click Send.
   Point out: status 200 and body `{"status":"ok"}`.
2. Show the `Predict churn (valid)` request. Click Send.
   Point out: status 200 and body with
   `churn_label`, `churn_probability`, `risk_level`.
3. Show the `Predict churn (invalid tenure: string)` request. Click Send.
   The body must have `"tenure": "12"` (string, with quotes).
   Point out: status 422, because `tenure` must be an integer.

## Part 2: Frontend in the browser (about 1 minute)
1. Switch to the Streamlit tab.
2. Fill the customer form. Click Predict.
3. Point out: churn prediction, probability, and risk level.
4. Show an error state if you can (for example stop the API to show the error message).

## Closing (15 seconds)
- Say: FastAPI API, Streamlit frontend, Docker, deployed on Render, model is XGBoost with
  test ROC-AUC 0.8235.
