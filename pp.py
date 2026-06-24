import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURABLE VARIABLES
# ==========================================
# Replace these with your desired Indian stocks (use .NS for NSE)
TICKER_1 = 'HDFCBANK.NS'
TICKER_2 = 'ICICIBANK.NS'
START_DATE = '2023-01-01'
END_DATE = '2024-01-01'
WINDOW = 20 # Lookback period for moving average and standard deviation

# ==========================================
# 2. FETCH HISTORICAL DATA
# ==========================================
def fetch_data(t1, t2, start, end):
    print(f"Fetching data for {t1} and {t2}...")
    data = yf.download([t1, t2], start=start, end=end)['Adj Close']
    data = data.dropna()
    return data

df = fetch_data(TICKER_1, TICKER_2, START_DATE, END_DATE)

# ==========================================
# 3. STATISTICAL VALIDATION (COINTEGRATION)
# ==========================================
# We test if the two stocks are cointegrated (meaning their spread is stationary)
score, p_value, _ = coint(df[TICKER_1], df[TICKER_2])
print(f"\nCointegration p-value: {p_value:.4f}")

if p_value < 0.05:
    print("Result: Stocks are likely cointegrated. Statistical arbitrage is viable.")
else:
    print("Result: Stocks do NOT appear cointegrated. Trading this pair is highly risky.")

# ==========================================
# 4. CALCULATE SPREAD & HEDGE RATIO
# ==========================================
# We use Ordinary Least Squares (OLS) regression to find the dynamic hedge ratio
# instead of a simple 1:1 subtraction, which makes the model mathematically robust.
X = sm.add_constant(df[TICKER_2])
model = sm.OLS(df[TICKER_1], X).fit()
hedge_ratio = model.params[TICKER_2]

print(f"Calculated Hedge Ratio: {hedge_ratio:.4f}")

# Spread formula: Stock1 - (Hedge Ratio * Stock2)
df['Spread'] = df[TICKER_1] - (hedge_ratio * df[TICKER_2])

# ==========================================
# 5. CALCULATE Z-SCORE & GENERATE SIGNALS
# ==========================================
# Calculate rolling statistics
df['Spread_Mean'] = df['Spread'].rolling(window=WINDOW).mean()
df['Spread_Std'] = df['Spread'].rolling(window=WINDOW).std()

# Z-Score Calculation
df['Z_Score'] = (df['Spread'] - df['Spread_Mean']) / df['Spread_Std']

# Initialize signals
df['Signal'] = 0

# Trading Logic:
# Buy the spread (Long T1, Short T2) when Z-score drops below -2
df.loc[df['Z_Score'] < -2.0, 'Signal'] = 1 

# Sell the spread (Short T1, Long T2) when Z-score exceeds +2
df.loc[df['Z_Score'] > 2.0, 'Signal'] = -1 

# Exit positions when the spread reverts to the mean (Z-score between -0.5 and 0.5)
df.loc[abs(df['Z_Score']) < 0.5, 'Signal'] = 0 

# Forward-fill signals to hold positions until an exit is triggered
df['Position'] = df['Signal'].replace(to_replace=0, method='ffill')

# ==========================================
# 6. VISUALIZATION
# ==========================================
plt.figure(figsize=(14, 7))
plt.plot(df.index, df['Z_Score'], label='Z-Score', color='blue')
plt.axhline(2.0, color='red', linestyle='--', label='Short Signal (+2)')
plt.axhline(-2.0, color='green', linestyle='--', label='Long Signal (-2)')
plt.axhline(0, color='black', alpha=0.5)
plt.title(f'Statistical Arbitrage Z-Score: {TICKER_1} vs {TICKER_2}')
plt.xlabel('Date')
plt.ylabel('Z-Score')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()