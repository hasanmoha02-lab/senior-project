# XRP Price Prediction Using Machine Learning and Deep Learning

## Project Overview
This senior project investigates the application of machine learning and deep learning techniques to predict the next-day closing price of XRP cryptocurrency.

The project explores the impact of technical indicators, liquidity indicators, and Mutual Information (MI) feature selection on prediction performance.

## Models Used
- Linear Regression (LR)
- Random Forest (RF)
- XGBoost (XGB)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)

## Methodology
- Data preprocessing
- Feature engineering
- Technical and liquidity indicators
- Mutual Information feature selection
- Model training and evaluation
- Comparative performance analysis
- 
## Mutual Information (MI) Feature Selection

Mutual Information (MI) is a central component of this project. It is used to select relevant technical features based on their relationship with the next-day XRP closing price.

The study investigates different MI thresholds while maintaining five basic market features and evaluating different combinations of liquidity indicators.

The objective is to assess the impact of feature selection and liquidity indicators on the predictive performance of machine learning and deep learning models.
## Evaluation Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow
- XGBoost

## Project Status
The academic project is currently in progress. The full report and detailed experimental results are not publicly available at this stage.
## How to Run

1. Clone the repository:

```bash
git clone https://github.com/hasanmoha02-lab/senior-project.git
cd senior-project
```

2. Install the required libraries:

```bash
python3 -m pip install -r requirements.txt
```

3. Run the Python script:

```bash
python3 XRP_Price_Prediction.py
```

## Dataset

The historical XRP/USDT daily market data is included in the repository as `Binance_XRPUSDT_d.csv`.

## Output

The experimental results are saved in the `XRP_MI_45_Results` folder in the user's home directory.

Note: Training all models may take considerable time.

