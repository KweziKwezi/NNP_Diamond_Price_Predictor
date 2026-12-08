## KNN Diamond Price Predictor

A neural network built with Keras that predicts the price of a diamond from its physical characteristics, served as an interactive web app with Streamlit.

**Live app:** [ADD YOUR STREAMLIT LINK HERE](https://nnpdiamondpricepredictor-9rfc9qkmrwjp7bnivmscda.streamlit.app/)



---

## What this project is

I built this to practise the full deep learning workflow on a regression problem: preparing the data, building and tuning a neural network, checking it against a classical baseline, and then packaging it so someone else can actually use it.

You enter a diamond's carat, cut, colour, clarity and measurements, and the app returns an estimated price in US dollars.

## Dataset

- **Source:** the *Diamonds Prices 2022* dataset on Kaggle (~54,000 diamonds).
- **Target:** `price` (US dollars).
- **Features (9):**

| Feature | Type | Description |
|---|---|---|
| `carat` | numeric | Weight of the diamond |
| `cut` | categorical | Fair, Good, Very Good, Premium, Ideal |
| `color` | categorical | D (best) to J (worst) |
| `clarity` | categorical | I1 (worst) to IF (best) |
| `depth` | numeric | Total depth percentage |
| `table` | numeric | Width of the top facet relative to the widest point |
| `x`, `y`, `z` | numeric | Length, width and depth in mm |

## Preprocessing

All preprocessing is wrapped in a single scikit-learn `ColumnTransformer`, so training and the app use exactly the same transformations.

- Dropped the leftover index column (`Unnamed: 0`).
- **Numeric features** (`carat`, `depth`, `table`, `x`, `y`, `z`) are standardised with `StandardScaler` (mean 0, standard deviation 1). Neural networks train faster and more stably when inputs are on similar scales.
- **Categorical features** (`cut`, `color`, `clarity`) are one-hot encoded with `OneHotEncoder`, giving 26 input features in total.
- **Train/test split:** 80/20 with `random_state=42`. The preprocessor is fitted on the training set only, to avoid data leakage.
- **Target scaling:** prices are divided by 100 during training so the loss values start small and gradients stay stable. Predictions are multiplied by 100 to get back to dollars.

## Model

A fully connected feed-forward network:

```
Input (26)
  → Dense(256, ReLU) → BatchNormalization
  → Dense(128, ReLU) → BatchNormalization
  → Dense(64,  ReLU) → BatchNormalization
  → Dense(32,  ReLU)
  → Dense(1)            # linear output for regression
```

- **Hidden activation: ReLU.** Fast, simple, and avoids vanishing gradients. It adds the non-linearity that lets the network learn curved relationships such as the way price rises steeply with carat.
- **Output activation: none (linear).** Price is a continuous value, so the output shouldn't be squashed.
- **Batch normalisation** between layers to stabilise and speed up training.
- **Loss and optimiser:** mean absolute error (MAE) with the Adam optimiser. MAE is robust to the expensive outliers in this dataset and is easy to read as an average dollar error.
- **Callbacks:**
  - `EarlyStopping` (patience 15, `restore_best_weights=True`) stops training when validation loss stops improving and rolls back to the best epoch.
  - `ReduceLROnPlateau` (factor 0.5, patience 5) halves the learning rate when progress stalls.
- **Batch size:** 256, up to 200 epochs (training stopped early, around epoch 77).

## Tuning process

I tuned by reading the training vs validation loss curves and changing one thing at a time:

| Version | What I changed | What happened |
|---|---|---|
| 1 | 5 hidden layers (512→32), `Dropout(0.3)` after every layer, batch size 32, 100 epochs | **Underfitting.** Training loss flatlined around 8.7 (~$870 error) and validation loss was erratic with spikes. Too much dropout, and dropout placed before BatchNorm. |
| 2 | Removed dropout, reduced to 4 hidden layers (256→32) | Much better. Validation MAE dropped to ~3.0 (~$300), but the curves showed mild overfitting after about epoch 15. |
| 3 | Batch size 32 → 256, added `EarlyStopping` and `ReduceLROnPlateau` | Smooth, stable curves, small stable gap between training and validation loss, and faster training. Validation MAE ~2.7 (~$270). |

## Results

I compared the network against a Random Forest (200 trees) on the same split, measuring MAE in real dollars:

| Model | MAE (USD) |
|---|---|
| Random Forest | **$268** |
| Neural network | **$272** |

The network matches the Random Forest to within about 1.5%. The usual finding for tabular data is that tree-based models are very hard to beat, so reaching parity with a neural network is a good result. The mean diamond price is roughly $3,900, so the average error is around 7%.

## Limitations

- The test set was also used as the validation set for early stopping and tuning, so the reported score is slightly optimistic. A cleaner setup would use a separate validation split and score the test set only once.
- Error is not uniform: expect larger dollar errors on expensive diamonds than on cheap ones.
- The model only knows the ranges in the training data, so unusual inputs will give unreliable estimates.
- It estimates a market price from the dataset's 2022 prices. It is not a valuation.

## Ideas for improvement

- Train on `log1p(price)` to handle the right-skewed target.
- Add a `volume = x * y * z` feature.
- Compare against XGBoost / LightGBM.
- Use a separate validation set and ensemble several seeds.
- Remove the few rows with impossible zero dimensions.

## Run it locally

```bash
git clone https://github.com/KweziKwezi/NNP_Diamond_Price_Predictor.git
cd NNP_Diamond_Price_Predictor
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
├── app.py                  # Streamlit app
├── DiamondNPP.ipynb        # Notebook: preprocessing, training, evaluation
├── diamond_model.keras     # Trained Keras model
├── preprocessor.joblib     # Fitted ColumnTransformer
├── meta.json               # Column order and target scale
├── requirements.txt
└── README.md
```

## Tech stack

Python, pandas, scikit-learn, TensorFlow/Keras, Streamlit, joblib.
