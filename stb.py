"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STATISTICAL ARBITRAGE: PAIRS TRADING WITH REGIME SWITCHING               ║
║   A Complete Beginner-Friendly Implementation                               ║
║   For: Quant & ML Internship Project                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

────────────────────────────────────────────────────────────────────────────────
  INSTALL DEPENDENCIES FIRST (run this in your terminal):
  pip install yfinance statsmodels hmmlearn matplotlib seaborn scipy numpy pandas
────────────────────────────────────────────────────────────────────────────────

WHAT IS THIS STRATEGY? (Plain English)
────────────────────────────────────────
  Think of Coca-Cola (KO) and Pepsi (PEP). They are competitors:
  - Same customers, same raw materials, same economic pressures
  - Their stock prices TEND TO MOVE TOGETHER over time

  Now imagine KO suddenly jumps +5% while PEP barely moves.
  That's UNUSUAL. Our strategy bets the gap will close:
     → SHORT KO  (we expect it to fall back down)
     → LONG  PEP (we expect it to rise back up)

  The "spread" = the gap between the two stock prices
  We trade it when it gets unusually wide, and exit when it narrows.

  EXTRA EDGE: We also detect "market regimes" (calm vs. panic) using
  a Hidden Markov Model. During panic (like COVID crash), all correlations
  break down, so we PAUSE trading and protect our capital.

CONCEPTS COVERED:
  ① Cointegration  — finding pairs whose spread is mean-reverting
  ② ADF Test       — statistically proving mean-reversion
  ③ Kalman Filter  — dynamically tracking the hedge ratio over time
  ④ Z-Score        — measuring how "abnormal" the current spread is
  ⑤ Hidden Markov Model (HMM) — detecting calm vs. volatile regimes
  ⑥ Signal Generation — when to enter, hold, and exit trades
  ⑦ Backtesting    — simulating historical performance with real costs
  ⑧ Sharpe Ratio   — measuring risk-adjusted returns
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# IMPORTS — The libraries we need
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import numpy as np                              # Math and array operations
import pandas as pd                             # Data manipulation
import yfinance as yf                           # Download stock prices from Yahoo Finance
import matplotlib.pyplot as plt                # Plotting
import matplotlib.gridspec as gridspec          # Advanced plot layouts
import matplotlib.patches as mpatches          # Plot legends
from statsmodels.tsa.stattools import coint, adfuller  # Cointegration & ADF test
from hmmlearn import hmm                        # Hidden Markov Model
from scipy import stats                         # Statistical functions
import warnings
import itertools

warnings.filterwarnings('ignore')
np.random.seed(42)                             # Makes results reproducible
plt.style.use('dark_background')               # Dark theme for plots

print("✅ All libraries imported successfully!")
print("=" * 65)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIGURATION — Edit these settings to change the strategy behavior
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CONFIG = {
    # ── UNIVERSE: Stocks to scan for pairs ──────────────────────────────────
    # Pick stocks in the SAME SECTOR for better cointegration.
    # Same sector = same industry forces = their prices move together.
    'TICKERS': [
        'KO',  'PEP',   # Beverages   — the most famous pairs trade in finance
        'JPM', 'BAC',   # Big Banks   — both driven by the same interest rate cycle
        'XOM', 'CVX',   # Oil Majors  — both track crude oil prices
        'GS',  'MS',    # Inv. Banks  — same deal flow, same market conditions
        'WMT', 'TGT',   # Retail      — same consumer spending trends
    ],

    # ── DATE RANGE ───────────────────────────────────────────────────────────
    'START_DATE': '2018-01-01',
    'END_DATE':   '2024-01-01',

    # ── COINTEGRATION THRESHOLD ───────────────────────────────────────────────
    # p-value < 0.05 means there's less than 5% chance the result is random.
    # Think of it like a "confidence score" — 0.05 = 95% confident.
    'COINT_PVALUE': 0.05,

    # ── Z-SCORE THRESHOLDS ───────────────────────────────────────────────────
    # Z-score = how many standard deviations from the average the spread is.
    # Example: Z = +2.0 means the spread is 2 std devs ABOVE its average.
    # We enter when the spread is unusually wide, exit when it normalizes.
    'Z_ENTRY': 1.5,    # Open a trade when |Z-score| exceeds this
    'Z_EXIT':  0.5,    # Close the trade when |Z-score| falls below this

    # ── ROLLING WINDOW ───────────────────────────────────────────────────────
    # How many past days to use when computing "average" and "std dev" of spread.
    # 30 days = roughly 1.5 months of trading days.
    'LOOKBACK': 30,

    # ── COSTS ────────────────────────────────────────────────────────────────
    # 0.001 = 0.1% per trade leg (buying or selling one stock).
    # Every time we enter/exit a pairs trade, we pay this on BOTH stocks.
    'TRANSACTION_COST': 0.001,

    # ── HMM SETTINGS ─────────────────────────────────────────────────────────
    'N_REGIMES': 2,     # 2 = calm regime + volatile regime

    # ── BENCHMARK ────────────────────────────────────────────────────────────
    'RISK_FREE_RATE': 0.04,   # 4% annual T-bill rate for Sharpe calculation
}

print("📊 Configuration loaded!")
print(f"   Stocks:    {CONFIG['TICKERS']}")
print(f"   Period:    {CONFIG['START_DATE']} → {CONFIG['END_DATE']}")
print(f"   Trade when |Z| > {CONFIG['Z_ENTRY']}  |  Exit when |Z| < {CONFIG['Z_EXIT']}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 1: DOWNLOAD PRICE DATA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  WHY "ADJUSTED CLOSE" AND NOT JUST "CLOSE"?
#  ────────────────────────────────────────────
#  The raw "Close" price has GAPS caused by dividends and stock splits.
#  Example: A stock at $100 pays a $2 dividend → next day opens at $98.
#  That looks like a -2% crash, but shareholders actually got the $2 in cash!
#
#  "Adjusted Close" corrects for these events so the price series
#  only reflects actual market movements. Always use adjusted prices
#  in quantitative analysis.
#
print("\n" + "=" * 65)
print("STEP 1: DOWNLOADING PRICE DATA")
print("=" * 65)


def download_prices(tickers, start, end):
    """
    Downloads adjusted close prices from Yahoo Finance via yfinance.

    Parameters:
        tickers (list[str]) : e.g. ['KO', 'PEP']
        start   (str)       : 'YYYY-MM-DD'
        end     (str)       : 'YYYY-MM-DD'

    Returns:
        pd.DataFrame : rows = trading days, columns = ticker symbols
    """
    print(f"\n   Downloading {len(tickers)} stocks from Yahoo Finance …")
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False)

    # auto_adjust=True makes 'Close' the adjusted close
    prices = raw['Close'].copy()

    # Remove ANY day where at least one stock has no data
    prices.dropna(inplace=True)

    print(f"   ✅ Got {len(prices)} trading days for {len(prices.columns)} stocks")
    print(f"   Date range: {prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"\n   Sample (first 3 rows):")
    print(prices.head(3).to_string())
    return prices


prices = download_prices(CONFIG['TICKERS'], CONFIG['START_DATE'], CONFIG['END_DATE'])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 2: FIND COINTEGRATED PAIRS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  WHAT IS COINTEGRATION? (vs. Correlation)
#  ─────────────────────────────────────────
#  CORRELATION  = "KO and PEP tend to move up/down on the same day"
#                  → This breaks during market crashes when fear drives everything
#
#  COINTEGRATION = "Even if KO and PEP drift apart short-term, a hidden
#                   economic force ALWAYS pulls them back together"
#                  → This is more stable because it reflects fundamental economics
#
#  Analogy: Two drunk friends leaving a bar together.
#  - Correlated  = they walk in the same direction right now
#  - Cointegrated = they're tied by a rope — they can wander, but never drift far
#
#  HOW TO TEST IT: Augmented Dickey-Fuller (ADF) Test
#  ────────────────────────────────────────────────────
#  The "spread" = Price_A - β × Price_B
#  If this spread is STATIONARY (mean-reverting, doesn't drift forever),
#  the pair is cointegrated.
#
#  ADF tests the NULL HYPOTHESIS: "the series has a unit root" (non-stationary).
#  Low p-value → we REJECT the null → the series IS stationary → good pair!
#
#  p-value < 0.05 = 95%+ confidence the spread is truly mean-reverting
#
print("\n" + "=" * 65)
print("STEP 2: FINDING COINTEGRATED PAIRS")
print("=" * 65)
print("""
   CONCEPT:
   We're searching for stock pairs where the spread between them
   is "stationary" — it always comes back to its historical average.

   The Engle-Granger test:
     1. Regress stock A on stock B → get hedge ratio β
     2. Compute residuals (spread) = A - β × B
     3. Run ADF test on residuals: is this stationary?
     4. If p-value < 0.05 → cointegrated → tradable pair!
""")


def find_cointegrated_pairs(prices, pvalue_threshold=0.05):
    """
    Tests every possible pair of stocks for cointegration.

    The Engle-Granger two-step test:
      Step 1: OLS regression to find the hedge ratio
      Step 2: ADF test on the residuals

    Parameters:
        prices             : DataFrame of adjusted close prices
        pvalue_threshold   : Pairs with p-value below this are cointegrated

    Returns:
        pd.DataFrame : Ranked list of cointegrated pairs
    """
    tickers = prices.columns.tolist()
    n = len(tickers)
    num_pairs = n * (n - 1) // 2
    pairs_found = []

    print(f"   Testing all {num_pairs} combinations …\n")

    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if j <= i:
                continue   # Skip (A,B) if we already tested (B,A)

            s1 = prices[t1]
            s2 = prices[t2]

            # statsmodels' coint() runs the full Engle-Granger test.
            # Returns: test_statistic, p_value, critical_values_at_[1%,5%,10%]
            score, pvalue, critical_vals = coint(s1, s2)

            # Pearson correlation for additional context
            corr = s1.corr(s2)

            status = "✅ COINTEGRATED" if pvalue < pvalue_threshold else "❌ not cointegrated"
            print(f"   {t1:5s} ↔ {t2:5s}  |  p={pvalue:.4f}  "
                  f"corr={corr:+.3f}  |  {status}")

            if pvalue < pvalue_threshold:
                pairs_found.append({
                    'Asset_1':    t1,
                    'Asset_2':    t2,
                    'P_Value':    round(pvalue, 4),
                    'ADF_Stat':   round(score, 4),
                    'Correlation': round(corr, 4),
                    'Confidence': f"{(1 - pvalue) * 100:.1f}%"
                })

    print()
    if not pairs_found:
        print("   ⚠️  No cointegrated pairs found at the 5% level.")
        print("       Tip: try a longer date range or different sectors.")
        return pd.DataFrame()

    df = pd.DataFrame(pairs_found).sort_values('P_Value').reset_index(drop=True)
    print(f"\n   Found {len(df)} cointegrated pair(s)!\n")
    print(df.to_string(index=False))
    return df


cointegrated_pairs = find_cointegrated_pairs(prices, CONFIG['COINT_PVALUE'])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 3: SELECT THE BEST PAIR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n" + "=" * 65)
print("STEP 3: SELECTING THE BEST PAIR")
print("=" * 65)

if cointegrated_pairs.empty:
    # Fallback to the classic KO/PEP pair even without cointegration proof
    ASSET_1, ASSET_2 = 'KO', 'PEP'
    print("   Using default pair KO / PEP (fallback)")
else:
    best = cointegrated_pairs.iloc[0]
    ASSET_1 = best['Asset_1']
    ASSET_2 = best['Asset_2']
    print(f"\n   Best pair: {ASSET_1} ↔ {ASSET_2}")
    print(f"   P-value:   {best['P_Value']} (lower = stronger cointegration)")
    print(f"   Confidence:{best['Confidence']} that this is real, not random")
    print(f"   Correlation: {best['Correlation']}")

price1 = prices[ASSET_1]   # The "Y" asset (we trade 1 unit of this)
price2 = prices[ASSET_2]   # The "X" asset (we trade β units of this)

print(f"\n   ASSET_1 ({ASSET_1}): mean price = ${price1.mean():.2f}")
print(f"   ASSET_2 ({ASSET_2}): mean price = ${price2.mean():.2f}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 4: KALMAN FILTER — DYNAMIC HEDGE RATIO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  WHAT IS A HEDGE RATIO?
#  ────────────────────────
#  When we trade the pair, we need to be DOLLAR-NEUTRAL: buy $X of asset1
#  and SHORT exactly $X worth of asset2. The "hedge ratio" β tells us how
#  many shares of asset2 to trade per share of asset1.
#
#  Simple approach: run a linear regression once and use that β forever.
#  PROBLEM: The relationship between stocks CHANGES over time.
#    KO/PEP β might be 0.8 in 2018 but 1.2 in 2023.
#    A fixed β creates a "stale spread" that's not really mean-reverting.
#
#  SOLUTION: Kalman Filter
#  ─────────────────────────
#  The Kalman Filter is an algorithm that continuously updates its estimate
#  of β as each new data point arrives. It's the "optimal" way to estimate
#  a hidden value that's slowly changing over time.
#
#  GPS ANALOGY:
#  - Your "prior belief" of position = yesterday's β estimate
#  - The "observation" = today's prices
#  - Kalman Filter = optimally blends prior + observation
#  - Output = today's best estimate of β
#
#  THE MATH (State Space Formulation):
#  ─────────────────────────────────────
#  State:         θ_t = [β_t, α_t]   (slope and intercept — both evolve over time)
#  Transition:    θ_t = θ_{t-1} + w_t        (random walk, w_t ~ N(0, Q))
#  Observation:   y_t = F_t · θ_t + v_t      (v_t ~ N(0, R))
#                 where y_t = price1_t,  F_t = [price2_t, 1]
#
#  Algorithm Steps Each Day:
#  ──────────────────────────
#  PREDICT:  R = P + Q              (grow uncertainty: relationships can drift)
#  INNOVATE: ε = y - F · θ         (how wrong was our prediction?)
#  GAIN:     K = R·F' / (F·R·F'+V) (how much to trust new data vs old?)
#  UPDATE:   θ = θ + K · ε         (revise our estimate)
#            P = (I - K·F) · R     (shrink uncertainty)
#
print("\n" + "=" * 65)
print("STEP 4: KALMAN FILTER — DYNAMIC HEDGE RATIO")
print("=" * 65)
print("""
   CONCEPT:
   Instead of a fixed hedge ratio, we track HOW the relationship
   between the two stocks CHANGES over time.

   Each day, the Kalman Filter:
     1. Predicts  where β will be today (based on yesterday)
     2. Observes  today's prices
     3. Updates   its estimate — blending prediction + observation
     4. Outputs   today's optimal β (hedge ratio)

   This prevents "stale" estimates that break the mean-reversion assumption.
""")


class KalmanFilterHedgeRatio:
    """
    A Kalman Filter that dynamically estimates the hedge ratio β (and intercept α)
    between two price series.

    The hedge ratio is modeled as a random walk:
        β_t = β_{t-1} + noise  (slowly drifting, never jumping wildly)

    Each new observation (price pair) updates our estimate optimally.

    Parameters:
        delta : Controls how fast β is allowed to change.
                Larger δ → β adapts faster but is noisier.
                Smaller δ → β changes slowly and smoothly.
        Vt    : Observation noise variance. Larger = less trust in prices.
    """

    def __init__(self, delta=1e-5, Vt=1e-3):
        self.delta = delta
        self.Vt = Vt

        # Q: State transition covariance (how much can β drift each day?)
        # delta / (1 - delta) is a standard parameterization
        self.Wt = (delta / (1.0 - delta)) * np.eye(2)

        # θ = [β, α]: initial state estimate
        # We start with β=1 (equal hedge) and α=0 (no intercept)
        self.theta = np.zeros(2)

        # P: Initial error covariance (how uncertain are we about θ at start?)
        self.P = np.zeros((2, 2))

        # R: Predicted (prior) error covariance — computed during predict step
        self.R = None

    def update(self, price1_today, price2_today):
        """
        Processes one new day of price data and returns updated estimates.

        Parameters:
            price1_today (float) : Today's price of asset 1 (the Y variable)
            price2_today (float) : Today's price of asset 2 (the X variable)

        Returns:
            theta  (np.array) : Updated [β, α]
            spread (float)    : price1 - β * price2 - α (the residual)
        """
        # Observation vector: y = F · θ + noise
        # F = [price2, 1]  because the model is: price1 = β*price2 + α
        F = np.array([price2_today, 1.0])

        # ── PREDICT STEP ──────────────────────────────────────────────────────
        # Allow the covariance to grow (the relationship can drift)
        if self.R is None:
            self.R = np.zeros((2, 2))
        else:
            self.R = self.P + self.Wt

        # ── UPDATE STEP ───────────────────────────────────────────────────────
        # Innovation = actual price1 minus predicted price1
        predicted_price1 = F @ self.theta
        innovation = price1_today - predicted_price1

        # Innovation variance (scalar) — how uncertain is the prediction?
        S = F @ self.R @ F.T + self.Vt

        # Kalman Gain = how much to weight the new observation
        #   K close to 1 → trust new data more
        #   K close to 0 → trust prior estimate more
        K = self.R @ F.T / S

        # Update state estimate: move toward new observation by K
        self.theta = self.theta + K * innovation

        # Update error covariance (shrinks because we learned something)
        I_KF = np.eye(2) - np.outer(K, F)
        self.P = I_KF @ self.R

        # The spread is the "unexplained" part after removing the linear relationship
        spread = price1_today - self.theta[0] * price2_today - self.theta[1]

        return self.theta.copy(), spread


def run_kalman_filter(price1, price2, delta=1e-5, Vt=1e-3):
    """
    Applies the Kalman Filter to the full price history.

    Returns a DataFrame with columns:
        hedge_ratio : Daily β estimate
        intercept   : Daily α estimate
        spread      : Daily spread = price1 - β*price2 - α
    """
    kf = KalmanFilterHedgeRatio(delta=delta, Vt=Vt)
    results = {'hedge_ratio': [], 'intercept': [], 'spread': []}

    for p1, p2 in zip(price1.values, price2.values):
        theta, spread = kf.update(p1, p2)
        results['hedge_ratio'].append(theta[0])
        results['intercept'].append(theta[1])
        results['spread'].append(spread)

    df = pd.DataFrame(results, index=price1.index)

    print(f"\n   Kalman Filter Results for {ASSET_1}/{ASSET_2}:")
    print(f"   Mean β (hedge ratio): {df['hedge_ratio'].mean():.4f}")
    print(f"   β range:  [{df['hedge_ratio'].min():.4f},  {df['hedge_ratio'].max():.4f}]")
    print(f"   → On average: 1 share of {ASSET_1} ≈ {df['hedge_ratio'].mean():.2f} shares of {ASSET_2}")
    print(f"   Spread mean: {df['spread'].mean():.4f}  (should be near 0)")
    print(f"   Spread std:  {df['spread'].std():.4f}")

    return df


kalman_df = run_kalman_filter(price1, price2)
spreads      = kalman_df['spread']
hedge_ratios = kalman_df['hedge_ratio']


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 5: COMPUTE THE ROLLING Z-SCORE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  WHAT IS A Z-SCORE?
#  ────────────────────
#  Z-score = (current_value − rolling_mean) / rolling_std
#
#  It answers: "How UNUSUAL is today's spread compared to recent history?"
#
#  Examples (with lookback = 30 days):
#    Z =  0.0  → spread is exactly at its 30-day average (totally normal)
#    Z = +1.5  → spread is 1.5 std devs ABOVE average (a bit high → consider shorting)
#    Z = +2.0  → spread is 2.0 std devs ABOVE average (very high → strong signal)
#    Z = -1.5  → spread is 1.5 std devs BELOW average (a bit low → consider buying)
#
#  WHY ROLLING? Because the "normal" level of the spread changes slowly over time.
#  Using the last 30 days is better than using all history.
#
print("\n" + "=" * 65)
print("STEP 5: COMPUTING THE ROLLING Z-SCORE")
print("=" * 65)


def compute_rolling_zscore(spread_series, lookback=30):
    """
    Computes the rolling Z-score of the spread.

    For each day t:
        μ_t = mean(spread[t-lookback : t])
        σ_t = std(spread[t-lookback : t])
        Z_t = (spread_t - μ_t) / σ_t

    First `lookback` values are NaN (not enough history yet).
    """
    s = pd.Series(spread_series)
    roll_mean = s.rolling(window=lookback, min_periods=lookback).mean()
    roll_std  = s.rolling(window=lookback, min_periods=lookback).std()

    # Replace zero std with NaN to avoid division-by-zero
    roll_std = roll_std.replace(0, np.nan)

    zscore = (s - roll_mean) / roll_std
    return zscore


zscores = compute_rolling_zscore(spreads, CONFIG['LOOKBACK'])

valid_z = zscores.dropna()
print(f"\n   Z-score Statistics (after {CONFIG['LOOKBACK']}-day warm-up):")
print(f"   Mean:    {valid_z.mean():.4f}  ← should be ≈ 0")
print(f"   Std Dev: {valid_z.std():.4f}  ← should be ≈ 1")
print(f"   Min:     {valid_z.min():.4f}")
print(f"   Max:     {valid_z.max():.4f}")

entry = CONFIG['Z_ENTRY']
print(f"\n   Days when spread is UNUSUALLY HIGH (Z > +{entry}): "
      f"{(valid_z > entry).sum()}  → potential SHORT signals")
print(f"   Days when spread is UNUSUALLY LOW  (Z < -{entry}): "
      f"{(valid_z < -entry).sum()}  → potential LONG signals")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 6: HIDDEN MARKOV MODEL — REGIME DETECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  WHY DO WE NEED REGIME DETECTION?
#  ─────────────────────────────────
#  During the 2020 COVID crash, 2008 Financial Crisis, or 2022 Fed rate hikes,
#  ALL correlations break down. Stocks that normally diverge started moving
#  in perfect lockstep — up AND down — driven by pure fear/greed.
#
#  Trading pairs during these "volatile regime" periods is DANGEROUS:
#  - The spread might widen to extreme values and keep going
#  - The cointegration relationship temporarily breaks
#  - We could suffer massive losses waiting for "mean reversion" that never comes
#
#  SOLUTION: Detect the regime, and ONLY trade during calm periods.
#
#  WHAT IS AN HMM?
#  ────────────────
#  HMM stands for Hidden Markov Model.
#  - "Hidden" = the market regime (calm/volatile) is NOT directly observable
#  - "Markov" = tomorrow's regime only depends on today's, not all past history
#  - "Model" = we learn the structure from data
#
#  What we CAN observe: daily price returns (which are large in volatile regimes)
#  What we INFER:       which hidden regime produced those returns
#
#  RAIN ANALOGY:
#  You're inside with no windows. You can't SEE the weather (hidden).
#  But you can observe whether people entering the building are wet (observable).
#  The HMM learns: "wet people → it was probably raining" from historical data.
#  Similarly: "big returns → market was probably in a volatile regime"
#
#  HOW IT LEARNS (Baum-Welch Algorithm):
#  ● The model starts with random parameters
#  ● Iteratively adjusts them to maximize the probability of the observed data
#  ● This is the Expectation-Maximization (EM) algorithm applied to HMMs
#
#  HOW IT PREDICTS (Viterbi Algorithm):
#  ● Given trained parameters and observed returns
#  ● Finds the most likely sequence of hidden states (regimes)
#
print("\n" + "=" * 65)
print("STEP 6: HIDDEN MARKOV MODEL — REGIME DETECTION")
print("=" * 65)
print("""
   CONCEPT:
   The HMM learns that calm markets have SMALL daily returns (low volatility)
   and volatile markets have LARGE daily returns (high volatility).

   From daily returns alone, it infers: "The market was probably CALM on
   day X and VOLATILE on day Y" — even though we can't observe the regime directly.

   We only execute trades when the HMM says: "Market is CALM right now."
""")


def detect_regimes(price1, price2, n_states=2):
    """
    Trains a Gaussian HMM to detect market regimes.

    Features used to characterize each day:
      - Return of asset 1
      - Return of asset 2
      (Both together capture whether the pair is behaving normally)

    Parameters:
        price1, price2 : Price series
        n_states       : Number of regimes (2 = calm + volatile)

    Returns:
        full_states (np.array) : Regime label for every day (same length as prices)
        model (GaussianHMM)    : Trained HMM
        calm_state (int)       : Which state number = the "calm" regime
    """
    # ── FEATURES ──────────────────────────────────────────────────────────────
    # We use RETURNS (% changes) not raw prices.
    # Prices are non-stationary (they wander), but returns are stationary.
    # Also: the HMM needs to distinguish regimes by behavior, not price level.
    ret1 = price1.pct_change().dropna()
    ret2 = price2.pct_change().dropna()

    common = ret1.index.intersection(ret2.index)
    ret1 = ret1.loc[common]
    ret2 = ret2.loc[common]

    features = np.column_stack([ret1.values, ret2.values])

    # ── TRAIN HMM ─────────────────────────────────────────────────────────────
    print(f"   Training Gaussian HMM ({n_states} states) …")
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type='full',    # Each state has its own full covariance matrix
        n_iter=2000,               # Max iterations of Baum-Welch
        random_state=42
    )
    model.fit(features)

    # ── PREDICT REGIMES ───────────────────────────────────────────────────────
    # Viterbi algorithm: finds the most likely state sequence
    states = model.predict(features)

    # ── IDENTIFY CALM vs VOLATILE STATE ───────────────────────────────────────
    # We don't know in advance which state number = calm.
    # RULE: the state with LOWER return variance = the calm state.
    state_info = []
    for s in range(n_states):
        mask = (states == s)
        if mask.sum() < 5:
            continue
        vol = np.std(features[mask, 0])          # Volatility of asset 1 returns
        days = mask.sum()
        state_info.append((s, vol, days))

    state_info.sort(key=lambda x: x[1])          # Sort by volatility (lowest first)
    calm_state    = state_info[0][0]              # Lowest vol = calm
    volatile_state = state_info[-1][0]            # Highest vol = volatile

    # ── PRINT RESULTS ─────────────────────────────────────────────────────────
    print(f"\n   Transition Matrix (prob of switching from row to col):")
    labels = [f'State {i}' for i in range(n_states)]
    tm = pd.DataFrame(model.transmat_.round(4), index=labels, columns=labels)
    print(tm.to_string())

    print(f"\n   Regime Characteristics:")
    for s, vol, days in state_info:
        tag = "CALM ✅  ← We TRADE here" if s == calm_state else "VOLATILE ❌ ← We PAUSE here"
        persistence = model.transmat_[s, s]
        print(f"\n   State {s}: {tag}")
        print(f"     Days in this state: {days}  ({days/len(states)*100:.1f}%)")
        print(f"     Daily volatility:   {vol*100:.3f}% per day")
        print(f"     Persistence:        {persistence:.3f}  "
              f"({persistence*100:.1f}% chance of staying in same state tomorrow)")

    # The states array is 1 row shorter than prices (because of pct_change dropna)
    # Pad the FRONT with the first detected state so it aligns with price1
    full_states = np.concatenate([[states[0]], states])

    return full_states, model, calm_state


regimes, hmm_model, calm_state = detect_regimes(
    price1, price2, CONFIG['N_REGIMES']
)

calm_days = (regimes == calm_state).sum()
print(f"\n   Summary: {calm_days} CALM days ({calm_days/len(regimes)*100:.1f}%) "
      f"and {len(regimes)-calm_days} VOLATILE days")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 7: GENERATE TRADING SIGNALS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  TRADING LOGIC (Decision Tree):
#  ────────────────────────────────
#
#  Each day, ask two questions:
#
#  Q1: What does the HMM say about today's regime?
#    → VOLATILE: Close any open trade. Sit flat. Protect capital.
#    → CALM:     Continue to Q2.
#
#  Q2: What does the Z-score say about the spread?
#    → Currently FLAT (no position):
#        Z > +1.5  → SPREAD IS HIGH → short it  (signal = -1)
#        Z < -1.5  → SPREAD IS LOW  → buy it    (signal = +1)
#    → Currently LONG spread (position = +1):
#        Z > -0.5  → Spread has risen back to normal → EXIT (signal = 0)
#    → Currently SHORT spread (position = -1):
#        Z < +0.5  → Spread has fallen back to normal → EXIT (signal = 0)
#
#  ⚠️  LOOKAHEAD BIAS WARNING:
#  We use YESTERDAY's signal to trade TODAY. This is critical!
#  Using today's Z-score to trade today is cheating — in real life
#  we don't know today's closing price until AFTER the market closes.
#
#  SIGNAL CONVENTION:
#    +1 = LONG the spread  = LONG asset1, SHORT (hedge_ratio × asset2)
#    -1 = SHORT the spread = SHORT asset1, LONG  (hedge_ratio × asset2)
#     0 = NO POSITION (flat)
#
print("\n" + "=" * 65)
print("STEP 7: GENERATING TRADING SIGNALS")
print("=" * 65)


def generate_signals(zscores, regimes, calm_state,
                     z_entry=1.5, z_exit=0.5):
    """
    Generates daily trading signals based on Z-score and market regime.

    Parameters:
        zscores    : Rolling Z-score series
        regimes    : HMM regime labels (one per day)
        calm_state : Which label means "calm" (safe to trade)
        z_entry    : |Z| > z_entry → enter a new trade
        z_exit     : |Z| < z_exit  → exit the current trade

    Returns:
        signals    : pd.Series with values in {-1, 0, +1}
        trades_log : DataFrame recording each trade event
    """
    signals = pd.Series(0.0, index=zscores.index)
    position = 0           # Current position: 0=flat, +1=long spread, -1=short spread
    trades_log = []

    for i in range(len(zscores)):
        z      = zscores.iloc[i]
        regime = regimes[i] if i < len(regimes) else calm_state
        in_calm_regime = (regime == calm_state)

        # Skip warm-up period where Z-score hasn't enough history
        if np.isnan(z):
            signals.iloc[i] = 0
            continue

        # ── VOLATILE REGIME: FORCE-CLOSE AND STAY FLAT ───────────────────────
        if not in_calm_regime:
            if position != 0:
                trades_log.append({
                    'Date':         zscores.index[i],
                    'Event':        'FORCE_CLOSE',
                    'Reason':       '⚠️  Volatile regime — protecting capital',
                    'Z_Score':      round(z, 3),
                    'Old_Position': position,
                    'New_Position': 0,
                })
            position = 0
            signals.iloc[i] = 0
            continue

        # ── CALM REGIME: TRADE ON Z-SCORE ────────────────────────────────────
        if position == 0:
            # Currently flat — look for an entry
            if z > z_entry:
                # Spread is ABOVE normal → SHORT the spread
                position = -1
                signals.iloc[i] = -1
                trades_log.append({
                    'Date':         zscores.index[i],
                    'Event':        'ENTER SHORT',
                    'Reason':       f'Z={z:.2f} > +{z_entry}  (spread unusually HIGH)',
                    'Z_Score':      round(z, 3),
                    'Old_Position': 0,
                    'New_Position': -1,
                })
            elif z < -z_entry:
                # Spread is BELOW normal → LONG the spread
                position = 1
                signals.iloc[i] = 1
                trades_log.append({
                    'Date':         zscores.index[i],
                    'Event':        'ENTER LONG',
                    'Reason':       f'Z={z:.2f} < -{z_entry}  (spread unusually LOW)',
                    'Z_Score':      round(z, 3),
                    'Old_Position': 0,
                    'New_Position': 1,
                })

        elif position == 1:
            # Currently LONG — hold until spread reverts toward zero
            signals.iloc[i] = 1
            if z > -z_exit:
                position = 0
                signals.iloc[i] = 0
                trades_log.append({
                    'Date':         zscores.index[i],
                    'Event':        'EXIT LONG',
                    'Reason':       f'Z={z:.2f} > -{z_exit}  (mean-reverted ✅)',
                    'Z_Score':      round(z, 3),
                    'Old_Position': 1,
                    'New_Position': 0,
                })

        elif position == -1:
            # Currently SHORT — hold until spread reverts toward zero
            signals.iloc[i] = -1
            if z < z_exit:
                position = 0
                signals.iloc[i] = 0
                trades_log.append({
                    'Date':         zscores.index[i],
                    'Event':        'EXIT SHORT',
                    'Reason':       f'Z={z:.2f} < +{z_exit}  (mean-reverted ✅)',
                    'Z_Score':      round(z, 3),
                    'Old_Position': -1,
                    'New_Position': 0,
                })

    return signals, pd.DataFrame(trades_log)


signals, trades_log = generate_signals(
    zscores, regimes, calm_state,
    z_entry=CONFIG['Z_ENTRY'],
    z_exit=CONFIG['Z_EXIT']
)

long_days  = (signals == 1).sum()
short_days = (signals == -1).sum()
flat_days  = (signals == 0).sum()

print(f"\n   Signal Distribution:")
print(f"   LONG  the spread:  {long_days:4d} days  ({long_days / len(signals) * 100:.1f}%)")
print(f"   SHORT the spread:  {short_days:4d} days  ({short_days / len(signals) * 100:.1f}%)")
print(f"   FLAT (no trade):   {flat_days:4d} days  ({flat_days / len(signals) * 100:.1f}%)")

if not trades_log.empty:
    print(f"\n   Total trade events: {len(trades_log)}")
    print(f"\n   Recent trades:")
    print(trades_log.tail(10).to_string(index=False))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 8: BACKTEST WITH TRANSACTION COSTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  WHAT IS BACKTESTING?
#  ─────────────────────
#  We replay history day by day and pretend we were trading in real time.
#  This shows us: "If I had used this strategy from 2018 to 2024,
#  how much money would I have made (or lost)?"
#
#  HOW WE COMPUTE DAILY P&L:
#  ──────────────────────────
#  When signal = +1 (LONG the spread):
#    We hold: LONG 1 unit of asset1, SHORT β units of asset2
#    Daily P&L = return(asset1) − β × return(asset2)
#
#  When signal = −1 (SHORT the spread):
#    We hold: SHORT 1 unit of asset1, LONG β units of asset2
#    Daily P&L = −return(asset1) + β × return(asset2)
#
#  When signal = 0 (FLAT):
#    Daily P&L = 0
#
#  TRANSACTION COSTS:
#  ───────────────────
#  Each time the signal changes, we pay a cost on BOTH legs:
#    Total cost = 2 × transaction_cost_per_leg
#    (We either buy or sell BOTH stocks each time we rebalance)
#
#  AVOIDING LOOKAHEAD BIAS:
#  ─────────────────────────
#  We use signal[t−1] to compute return on day t.
#  This simulates: "I decided to buy at yesterday's close,
#  and I hold through today's close, earning today's return."
#
print("\n" + "=" * 65)
print("STEP 8: BACKTESTING WITH TRANSACTION COSTS")
print("=" * 65)
print(f"\n   Transaction cost per leg: {CONFIG['TRANSACTION_COST'] * 100:.2f}%")
print(f"   Total cost per round-trip: {CONFIG['TRANSACTION_COST'] * 4 * 100:.2f}%  "
      f"(2 legs × 2 transactions: open + close)")


def backtest(price1, price2, hedge_ratios, signals,
             transaction_cost=0.001):
    """
    Simulates the pairs trading strategy on historical data.

    Key principle: Use signal[t-1] for day t's P&L (no lookahead bias).

    Parameters:
        price1, price2   : Price series for the two assets
        hedge_ratios     : Dynamic hedge ratio (from Kalman Filter)
        signals          : Trading signals (+1, 0, -1)
        transaction_cost : Fractional cost per leg per trade

    Returns:
        strat_returns  : Daily strategy returns (pd.Series)
        bench_returns  : Buy-and-hold average of both stocks
    """
    ret1 = price1.pct_change().fillna(0)    # Daily return of asset 1
    ret2 = price2.pct_change().fillna(0)    # Daily return of asset 2

    strat_returns = pd.Series(0.0, index=price1.index)
    prev_signal   = 0

    for t in range(1, len(signals)):
        # Use YESTERDAY's signal (lookahead bias prevention)
        sig = signals.iloc[t - 1]
        beta = hedge_ratios.iloc[t - 1]

        # ── GROSS RETURN ──────────────────────────────────────────────────────
        if sig == 1:
            # Long spread: long asset1, short β shares of asset2
            gross = ret1.iloc[t] - beta * ret2.iloc[t]
        elif sig == -1:
            # Short spread: short asset1, long β shares of asset2
            gross = -ret1.iloc[t] + beta * ret2.iloc[t]
        else:
            gross = 0.0

        # ── TRANSACTION COSTS ─────────────────────────────────────────────────
        # Pay cost ONLY when the position changes (entry or exit of trade)
        cost = 0.0
        if sig != prev_signal:
            cost = transaction_cost * 2    # Both legs (asset1 + asset2)

        strat_returns.iloc[t] = gross - cost
        prev_signal = sig

    # Benchmark: passive buy-and-hold of equal dollar amounts of both stocks
    bench_returns = (ret1 + ret2) / 2.0

    return strat_returns, bench_returns


strat_returns, bench_returns = backtest(
    price1, price2, hedge_ratios, signals,
    transaction_cost=CONFIG['TRANSACTION_COST']
)

print(f"\n   Backtest complete!")
print(f"   Strategy daily return: mean={strat_returns.mean()*100:.4f}%  "
      f"std={strat_returns.std()*100:.4f}%")
print(f"   Benchmark daily return: mean={bench_returns.mean()*100:.4f}%  "
      f"std={bench_returns.std()*100:.4f}%")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 9: PERFORMANCE METRICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
#  KEY METRICS EXPLAINED:
#  ──────────────────────
#  TOTAL RETURN: How much money you made in total over the period.
#    e.g., 35% total return over 6 years
#
#  ANNUAL RETURN: Total return converted to a per-year rate.
#    e.g., 35% over 6 years ≈ 5.2% per year (compound)
#
#  ANNUAL VOLATILITY: How wildly the returns fluctuate (risk measure).
#    e.g., 8% annual volatility = typical day is ±0.5%
#
#  SHARPE RATIO = (Annual Return − Risk-Free Rate) / Annual Volatility
#    → "How much return do you get per unit of risk?"
#    → Risk-free rate = what you'd earn in a T-bill (safe investment)
#    → Sharpe > 1.0 = decent  |  > 2.0 = great  |  > 3.0 = exceptional
#    → Pairs trading aims for high Sharpe because it's market-neutral
#      (long one, short the other → market moves cancel out!)
#
#  MAX DRAWDOWN: The largest peak-to-trough loss you experienced.
#    e.g., strategy peaks at +20%, then falls to +5% → drawdown = -15%
#    Important for risk management: can investors stomach this loss?
#
#  CALMAR RATIO = Annual Return / |Max Drawdown|
#    → "How much return per unit of worst-case loss?"
#    → Higher is better; > 1.0 is reasonable
#
#  WIN RATE: Percentage of trades that were profitable.
#    → Pairs trading typically targets 55-70% win rate
#
#  PROFIT FACTOR = Total Profit / Total Loss
#    → > 1.5 is generally considered good
#
print("\n" + "=" * 65)
print("STEP 9: PERFORMANCE METRICS")
print("=" * 65)


def compute_metrics(returns, signals, rf_rate=0.04, label="Strategy"):
    """
    Computes comprehensive performance metrics for a return series.

    Parameters:
        returns  : Daily return series
        signals  : Signal series (used to identify individual trades)
        rf_rate  : Annual risk-free rate
        label    : Name for printing

    Returns:
        dict with all metrics + cumulative return and drawdown series
    """
    r = returns.dropna()
    n_years = len(r) / 252.0       # 252 trading days per year

    # ── RETURN METRICS ────────────────────────────────────────────────────────
    cumulative   = (1 + r).cumprod()
    total_return = cumulative.iloc[-1] - 1
    annual_ret   = (1 + total_return) ** (1.0 / n_years) - 1

    # ── RISK METRICS ──────────────────────────────────────────────────────────
    annual_vol = r.std() * np.sqrt(252)

    # ── SHARPE RATIO ──────────────────────────────────────────────────────────
    daily_rf  = (1 + rf_rate) ** (1.0 / 252) - 1
    excess_r  = r - daily_rf
    sharpe    = (excess_r.mean() / r.std()) * np.sqrt(252) if r.std() > 0 else 0

    # ── DRAWDOWN ──────────────────────────────────────────────────────────────
    rolling_max  = cumulative.expanding().max()
    drawdown     = (cumulative - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    calmar       = annual_ret / abs(max_drawdown) if max_drawdown != 0 else np.inf

    # ── TRADE-LEVEL ANALYSIS ──────────────────────────────────────────────────
    # Identify individual complete trades (entry → exit)
    trade_pnls = []
    current_pnl = 0.0
    in_trade = False

    aligned_signals = signals.reindex(r.index).fillna(0)

    for i in range(len(r)):
        sig = aligned_signals.iloc[i]
        if sig != 0 and not in_trade:
            in_trade = True
            current_pnl = 0.0
        if in_trade:
            if sig != 0:
                current_pnl += r.iloc[i]
            else:
                trade_pnls.append(current_pnl)
                in_trade = False
                current_pnl = 0.0

    if in_trade and current_pnl != 0:
        trade_pnls.append(current_pnl)

    n_trades    = len(trade_pnls)
    win_rate    = np.mean([p > 0 for p in trade_pnls]) if n_trades else 0
    gross_win   = sum(p for p in trade_pnls if p > 0) or 0
    gross_loss  = abs(sum(p for p in trade_pnls if p < 0)) or 1e-9
    profit_factor = gross_win / gross_loss

    # ── DISPLAY ───────────────────────────────────────────────────────────────
    box_width = 55
    print(f"\n   ┌{'─' * box_width}┐")
    print(f"   │  {label:^{box_width - 2}} │")
    print(f"   ├{'─' * box_width}┤")
    print(f"   │  Total Return  :   {total_return:>10.2%}                        │")
    print(f"   │  Annual Return :   {annual_ret:>10.2%}  (CAGR)                  │")
    print(f"   │  Annual Vol    :   {annual_vol:>10.2%}                           │")
    print(f"   │  Sharpe Ratio  :   {sharpe:>10.2f}  (>1 good, >2 great)         │")
    print(f"   │  Max Drawdown  :   {max_drawdown:>10.2%}                          │")
    print(f"   │  Calmar Ratio  :   {calmar:>10.2f}                               │")
    print(f"   │  Win Rate      :   {win_rate:>10.1%}  ({n_trades} completed trades) │")
    print(f"   │  Profit Factor :   {profit_factor:>10.2f}                           │")
    print(f"   └{'─' * box_width}┘")

    return {
        'cumulative':   cumulative,
        'drawdown':     drawdown,
        'total_return': total_return,
        'annual_ret':   annual_ret,
        'annual_vol':   annual_vol,
        'sharpe':       sharpe,
        'max_drawdown': max_drawdown,
        'calmar':       calmar,
        'win_rate':     win_rate,
        'n_trades':     n_trades,
    }


strat_metrics = compute_metrics(
    strat_returns, signals, CONFIG['RISK_FREE_RATE'],
    label=f"PAIRS STRATEGY  ({ASSET_1} / {ASSET_2})"
)
bench_metrics = compute_metrics(
    bench_returns, signals * 0, CONFIG['RISK_FREE_RATE'],
    label=f"BUY & HOLD BENCHMARK  ({ASSET_1} + {ASSET_2})"
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 10: VISUALIZATION DASHBOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n" + "=" * 65)
print("STEP 10: BUILDING VISUALIZATION DASHBOARD")
print("=" * 65)


def plot_dashboard(price1, price2, spreads, zscores, hedge_ratios,
                   regimes, signals, strat_metrics, bench_metrics,
                   asset1, asset2, calm_state, config):
    """
    Creates a 6-panel analytical dashboard saved as a PNG.

    Panels:
      [1] Normalized price paths + regime shading
      [2] Kalman-Filter dynamic hedge ratio over time
      [3] Z-score of spread + entry/exit thresholds + trade signals
      [4] HMM regime shading on rolling spread volatility
      [5] Cumulative return: strategy vs buy-and-hold
      [6] Drawdown comparison
    """

    CALM_COLOR    = '#00e676'   # Bright green
    VOLATILE_COLOR = '#ef5350'  # Red
    LONG_COLOR    = '#42a5f5'   # Blue
    SHORT_COLOR   = '#ffa726'   # Orange
    STRATEGY_COLOR = '#00e676'
    BENCH_COLOR   = '#78909c'
    BG_COLOR      = '#0d1117'
    PANEL_BG      = '#161b22'
    GRID_COLOR    = '#21262d'
    TEXT_COLOR    = '#c9d1d9'
    MUTED_COLOR   = '#8b949e'

    fig = plt.figure(figsize=(22, 26), facecolor=BG_COLOR)
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3,
                            top=0.94, bottom=0.04, left=0.07, right=0.97)

    dates = price1.index

    def style_ax(ax, title):
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=MUTED_COLOR, labelsize=8)
        ax.set_title(title, color=TEXT_COLOR, fontsize=11,
                     fontweight='bold', pad=10)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.6)
        ax.yaxis.label.set_color(MUTED_COLOR)
        ax.xaxis.label.set_color(MUTED_COLOR)

    # ── PANEL 1: NORMALIZED PRICE PATHS ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, f'① Normalized Prices: {asset1} vs {asset2}')

    p1_norm = price1 / price1.iloc[0] * 100
    p2_norm = price2 / price2.iloc[0] * 100

    # Shade volatile periods
    reg_arr = regimes[:len(dates)]
    for i in range(len(dates) - 1):
        if reg_arr[i] != calm_state:
            ax1.axvspan(dates[i], dates[i + 1],
                        alpha=0.18, color=VOLATILE_COLOR, linewidth=0)

    ax1.plot(dates, p1_norm, color=LONG_COLOR,  linewidth=1.5, label=asset1)
    ax1.plot(dates, p2_norm, color=SHORT_COLOR, linewidth=1.5, label=asset2)
    ax1.set_ylabel('Price (Base = 100)')

    calm_p   = mpatches.Patch(color=CALM_COLOR,    alpha=0.4, label='Calm Regime')
    vol_p    = mpatches.Patch(color=VOLATILE_COLOR, alpha=0.4, label='Volatile Regime')
    ax1.legend(handles=[ax1.lines[0], ax1.lines[1], calm_p, vol_p],
               facecolor=PANEL_BG, edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR, fontsize=8, loc='upper left')

    # ── PANEL 2: DYNAMIC HEDGE RATIO ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, '② Kalman Filter: Dynamic Hedge Ratio (β)')

    ax2.plot(dates, hedge_ratios, color='#ab47bc', linewidth=1.5, label='β')
    ax2.axhline(hedge_ratios.mean(), color=TEXT_COLOR, linestyle='--',
                linewidth=1, alpha=0.6, label=f'Mean β = {hedge_ratios.mean():.3f}')
    ax2.fill_between(dates, hedge_ratios, hedge_ratios.mean(),
                     alpha=0.15, color='#ab47bc')
    ax2.set_ylabel(f'β  (shares of {asset2} per share of {asset1})')
    ax2.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR, fontsize=8)

    # ── PANEL 3: Z-SCORE + SIGNALS ───────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :])
    style_ax(ax3, '③ Spread Z-Score with Trading Signals')

    # Shade trade periods
    for i in range(len(dates) - 1):
        sig = signals.iloc[i]
        if sig == 1:
            ax3.axvspan(dates[i], dates[i + 1],
                        alpha=0.25, color=LONG_COLOR, linewidth=0)
        elif sig == -1:
            ax3.axvspan(dates[i], dates[i + 1],
                        alpha=0.25, color=SHORT_COLOR, linewidth=0)

    ax3.plot(dates, zscores, color=TEXT_COLOR, linewidth=0.9, alpha=0.85)
    ax3.axhline(0, color=GRID_COLOR, linewidth=0.8)

    entry = config['Z_ENTRY']
    exit_ = config['Z_EXIT']
    ax3.axhline( entry, color=SHORT_COLOR, linestyle='--', linewidth=1.5,
                 label=f'+{entry} Short Entry', alpha=0.9)
    ax3.axhline(-entry, color=LONG_COLOR,  linestyle='--', linewidth=1.5,
                 label=f'-{entry} Long Entry',  alpha=0.9)
    ax3.axhline( exit_, color=MUTED_COLOR, linestyle=':', linewidth=1.0, alpha=0.5)
    ax3.axhline(-exit_, color=MUTED_COLOR, linestyle=':', linewidth=1.0, alpha=0.5)

    ax3.set_ylim(-5, 5)
    ax3.set_ylabel('Z-Score (Standard Deviations from Mean)')

    long_p  = mpatches.Patch(color=LONG_COLOR,  alpha=0.4, label='Long Period')
    short_p = mpatches.Patch(color=SHORT_COLOR, alpha=0.4, label='Short Period')
    ax3.legend(handles=[ax3.lines[0], ax3.lines[1], ax3.lines[2], long_p, short_p],
               facecolor=PANEL_BG, edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR, fontsize=9, loc='upper right')

    # ── PANEL 4: REGIME MAP ───────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    style_ax(ax4, '④ HMM Market Regime Detection')

    roll_vol = pd.Series(spreads.values, index=dates).rolling(20).std()
    ax4.plot(dates, roll_vol, color=TEXT_COLOR, linewidth=0.8, alpha=0.7)

    for i in range(len(dates) - 1):
        r = reg_arr[i]
        c = CALM_COLOR if r == calm_state else VOLATILE_COLOR
        ax4.axvspan(dates[i], dates[i + 1], alpha=0.2, color=c, linewidth=0)

    ax4.set_ylabel('Rolling Spread Volatility (20d)')
    calm_p = mpatches.Patch(color=CALM_COLOR,    alpha=0.5, label='Calm  ✅ (We Trade)')
    vol_p  = mpatches.Patch(color=VOLATILE_COLOR, alpha=0.5, label='Volatile ❌ (We Pause)')
    ax4.legend(handles=[calm_p, vol_p], facecolor=PANEL_BG,
               edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=9)

    # ── PANEL 5: CUMULATIVE RETURNS ───────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    style_ax(ax5, '⑤ Cumulative Returns: Strategy vs Benchmark')

    cum_s = (strat_metrics['cumulative'] - 1) * 100
    cum_b = (bench_metrics['cumulative'] - 1) * 100

    ax5.plot(cum_s.index, cum_s, color=STRATEGY_COLOR, linewidth=2.0,
             label=f'Pairs Strategy  ({strat_metrics["total_return"]*100:.1f}%)')
    ax5.plot(cum_b.index, cum_b, color=BENCH_COLOR, linewidth=1.5,
             linestyle='--',
             label=f'Buy & Hold  ({bench_metrics["total_return"]*100:.1f}%)')
    ax5.axhline(0, color=GRID_COLOR, linewidth=0.8)
    ax5.fill_between(cum_s.index, cum_s, 0,
                     where=cum_s > 0, alpha=0.08, color=STRATEGY_COLOR)
    ax5.fill_between(cum_s.index, cum_s, 0,
                     where=cum_s < 0, alpha=0.12, color=VOLATILE_COLOR)

    ax5.set_ylabel('Cumulative Return (%)')
    ax5.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR, fontsize=9)

    # ── PANEL 6: DRAWDOWN ─────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[3, :])
    style_ax(ax6, '⑥ Drawdown Analysis')

    dd_s = strat_metrics['drawdown'] * 100
    dd_b = bench_metrics['drawdown'] * 100

    ax6.fill_between(dd_s.index, dd_s, 0, alpha=0.5,
                     color=VOLATILE_COLOR, label='Strategy Drawdown')
    ax6.fill_between(dd_b.index, dd_b, 0, alpha=0.3,
                     color=BENCH_COLOR,   label='Benchmark Drawdown')
    ax6.plot(dd_s.index, dd_s, color=VOLATILE_COLOR, linewidth=0.8)

    ax6.set_ylabel('Drawdown (%)')
    ax6.set_xlabel('Date')
    ax6.annotate(f"Strategy Max DD: {strat_metrics['max_drawdown']*100:.1f}%",
                 xy=(dd_s.idxmin(), strat_metrics['max_drawdown']*100),
                 xytext=(20, 20), textcoords='offset points',
                 color=TEXT_COLOR, fontsize=8,
                 arrowprops=dict(arrowstyle='->', color=MUTED_COLOR))
    ax6.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR,
               labelcolor=TEXT_COLOR, fontsize=9)

    # ── SUPTITLE ──────────────────────────────────────────────────────────────
    fig.suptitle(
        f'Statistical Arbitrage Dashboard  |  {asset1} / {asset2}\n'
        f'Sharpe {strat_metrics["sharpe"]:.2f}  ·  '
        f'Total Return {strat_metrics["total_return"]*100:.1f}%  ·  '
        f'Max Drawdown {strat_metrics["max_drawdown"]*100:.1f}%  ·  '
        f'Win Rate {strat_metrics["win_rate"]*100:.1f}%  ·  '
        f'{strat_metrics["n_trades"]} Trades',
        color=TEXT_COLOR, fontsize=14, fontweight='bold'
    )

    plt.savefig('pairs_trading_dashboard.png',
                dpi=150, bbox_inches='tight',
                facecolor=BG_COLOR, edgecolor='none')
    print("   ✅ Dashboard saved as 'pairs_trading_dashboard.png'")
    plt.show()
    return fig


fig = plot_dashboard(
    price1, price2, spreads, zscores, hedge_ratios,
    regimes, signals, strat_metrics, bench_metrics,
    ASSET_1, ASSET_2, calm_state, CONFIG
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FINAL SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n" + "═" * 65)
print("  COMPLETE — HERE IS WHAT WE BUILT")
print("═" * 65)
print(f"""
  ① Data       — {len(prices)} trading days of {len(prices.columns)} stocks from Yahoo Finance
  ② Pairs      — Tested {len(prices.columns)*(len(prices.columns)-1)//2} pairs, found cointegrated ones using ADF
  ③ Best Pair  — {ASSET_1} / {ASSET_2}
  ④ Hedge Ratio— Kalman Filter tracks β dynamically (adapts daily)
  ⑤ Z-Score    — Rolling {CONFIG['LOOKBACK']}-day window detects spread extremes
  ⑥ Regime     — HMM with {CONFIG['N_REGIMES']} states (calm=trade, volatile=pause)
  ⑦ Signals    — Entry |Z|>{CONFIG['Z_ENTRY']}  |  Exit |Z|<{CONFIG['Z_EXIT']}  |  Pause if volatile
  ⑧ Backtest   — Daily P&L with {CONFIG['TRANSACTION_COST']*100:.1f}% cost per leg
  ⑨ Metrics    — Sharpe {strat_metrics['sharpe']:.2f}  |  Return {strat_metrics['total_return']*100:.1f}%  |  DD {strat_metrics['max_drawdown']*100:.1f}%

═══════════════════════════════════════════════════════════════════
  KEY CONCEPTS TO EXPLAIN IN YOUR INTERNSHIP PRESENTATION
═══════════════════════════════════════════════════════════════════

  1. STATIONARITY
     Stock prices drift forever (non-stationary) → can't predict them.
     But the SPREAD between cointegrated stocks IS stationary → predictable!
     This is WHY we trade the relationship, not the individual stocks.

  2. AUGMENTED DICKEY-FULLER TEST
     Formally tests: "Is this series stationary?"
     Null hypothesis = series has a unit root (non-stationary).
     Low p-value = reject null = stationary = our spread is safe to trade.

  3. KALMAN FILTER
     An optimal recursive algorithm for estimating hidden states.
     Every day: Predict → Observe → Update.
     Prevents stale hedge ratios that would corrupt the spread signal.

  4. HIDDEN MARKOV MODEL
     Unsupervised learning that finds hidden market regimes from returns.
     Learned via Baum-Welch (EM); decoded via Viterbi.
     Prevents trading during crisis periods when cointegration breaks.

  5. MARKET-NEUTRAL STRATEGY
     Long one stock + short another = exposure to SPREAD, not market.
     When the market drops 5%, both legs drop → losses offset!
     This is why pairs trading has a HIGH SHARPE RATIO.

  6. SHARPE RATIO
     The gold standard of risk-adjusted performance.
     >1 = decent, >2 = great, >3 = exceptional.
     Hedge funds aim for Sharpe > 1.5 consistently.
""")

print("  Dashboard → 'pairs_trading_dashboard.png'")
print("  All done! 🚀") 