# Diamond Price Predictor

Keras neural network that predicts diamond prices, served with Streamlit.

- Dataset: Kaggle Diamonds (~54k rows)
- Model: 256-128-64-32 dense network, BatchNorm, early stopping
- Results: NN MAE $272 vs Random Forest MAE $268

## Run locally
pip install -r requirements.txt
streamlit run app.py