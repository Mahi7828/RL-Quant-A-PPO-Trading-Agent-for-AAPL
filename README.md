# RL-Quant: A PPO Trading Agent for AAPL

> A reinforcement learning agent that learns to **Buy / Sell / Hold** Apple (AAPL) stock, trained with PPO on a custom Gymnasium environment and benchmarked against Buy-and-Hold and Moving Average Crossover strategies.

Course project for **ME228**, IIT Bombay.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-green)
![Gymnasium](https://img.shields.io/badge/Env-Gymnasium-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)

---

## Overview

Can a reinforcement learning agent learn to trade a stock profitably while keeping risk under control?

This project builds the full pipeline to find out:

1. Pull historical market data from the **Alpaca API**
2. Explore the data (trends, volatility, seasonality, outliers)
3. Engineer technical indicators
4. Build a **custom trading environment** with realistic costs
5. Train a **PPO agent** (Stable-Baselines3)
6. Compare it with classical strategies using risk metrics
7. Show the results in a **Streamlit dashboard**

---

## Pipeline

```
Alpaca API  ->  EDA  ->  Indicators + Scaling  ->  Trading Env  ->  PPO Training  ->  Backtest  ->  Dashboard
```

### 1. Data
- **Source:** Alpaca Market Data API (paper trading account)
- **Asset:** AAPL, daily bars
- **Range:** 2016-01-01 to 2020-05-01 (1,090 trading days)
- **Split:** 80% train / 20% test (time-ordered, no shuffling). The test window is roughly Jul 2019 to May 2020, which includes the COVID-19 crash.
- **Scaling:** `MinMaxScaler` fitted on the **training set only**, to avoid look-ahead leakage.

### 2. Exploratory Analysis
Closing price trends, SMA/EMA, Bollinger Bands, 30-day rolling volatility (volatility clustering), trading volume, correlation heatmaps, ACF/PACF, seasonal decomposition, and outlier detection with Isolation Forest.

### 3. Features
SMA (10, 20), EMA (10, 20), RSI (14), MACD + signal line, Bollinger Bands (upper, mid, lower).

### 4. Custom Trading Environment (`StockTradingEnv`)

| Component | Details |
|---|---|
| **Actions** | `0` Hold, `1` Buy 1 share, `2` Sell 1 share |
| **Observation** | Scaled price + indicators, plus balance, shares held, net worth, SMA and RSI |
| **Reward** | Change in net worth each step |
| **Overtrading penalty** | Extra penalty once the agent makes more than 10 trades |
| **Transaction fee** | 0.1% on each buy and sell |
| **Slippage** | Random -0.2% to +0.2% on the execution price |
| **Starting capital** | $10,000, max 100 shares |

### 5. PPO Agent

| Hyperparameter | Value |
|---|---|
| Policy | `MlpPolicy` |
| Learning rate | 5e-4 |
| `n_steps` | 2048 |
| Batch size | 64 |
| Gamma | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coef | 0.01 |
| Total timesteps | 100,000 |

---

## Results

Backtest on the held-out test period (includes the Feb-Mar 2020 crash):

| Strategy | Cumulative Return | Annualized Return | Annualized Volatility | Sharpe | Max Drawdown | Win Rate |
|---|---|---|---|---|---|---|
| Market / Buy & Hold | 46.79% | 56.82% | 40.85% | 1.39 | -30.43% | 53.95% |
| MA Crossover (10/50) | 40.84% | 49.39% | 19.81% | **2.49** | **-16.41%** | 35.35% |
| **PPO RL Agent** | -44.50% | -49.53% | 159.07% | -0.31 | -82.38% | 51.15% |

### What I learned (honest takeaways)

- **The PPO agent did not beat the baselines in this run.** Buy-and-Hold and the MA Crossover both finished well ahead, and MA Crossover had the best risk-adjusted return.
- The agent was very sensitive to the sudden COVID crash and had a large drawdown.
- In a simple run of the saved model the agent kept choosing the same action, which suggests the policy has not learned a rich strategy yet.
- The reward (raw change in net worth) has no explicit volatility or drawdown term, so "risk-aware" behavior comes only from fees and the overtrading penalty.

---

## Known Limitations

- **Single stock, single test window.** The test period is dominated by one crash-and-rebound event, so results may not generalize.
- **Trade size is fixed at 1 share**, which limits how much the agent can express a view.
- **Non-deterministic results.** Saved-model reloads can give different output; running the full code in a fresh file/kernel gives correct results.
- **Dashboard uses placeholder data.** The metrics table is filled with the backtest numbers above, but the time-series chart is simulated for demonstration.
- The agent's slippage is random, so results vary run to run unless seeds are fixed.

## Future Work

- Add risk-aware reward shaping (Sharpe-based reward, drawdown penalty, volatility term)
- Variable position sizing (fractional or multi-share actions)
- Hyperparameter tuning (Optuna) and multiple random seeds
- Walk-forward validation across several market regimes
- Try other algorithms (A2C, SAC, recurrent PPO) and multiple assets
- Connect the dashboard to live Alpaca paper-trading data

---

## Getting Started

### Installation

```bash
git clone https://github.com/Mahi7828/<repo-name>.git
cd <repo-name>
pip install alpaca-trade-api python-dotenv pandas numpy matplotlib seaborn \
            statsmodels scikit-learn scipy gymnasium stable-baselines3 \
            streamlit plotly
```

### Alpaca API keys

Create a free [Alpaca](https://alpaca.markets/) paper trading account and add your keys to a `.env` file (never commit this file):

```
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
```

### Run

1. Open the notebook and run all cells in order (data, features, environment, training, evaluation).
2. Launch the dashboard:

```bash
streamlit run trading_dashboard.py
```

---

## Tech Stack

Python, Alpaca API, Pandas, NumPy, Scikit-learn, Statsmodels, Gymnasium, Stable-Baselines3 (PPO), Matplotlib, Seaborn, Plotly, Streamlit

---

## Author

**Mahima Sahu**
B.Tech, Mechanical Engineering (Minor in ML & DS), IIT Bombay
[LinkedIn](https://www.linkedin.com/in/mahimasahu782836/) | [GitHub](https://github.com/Mahi7828)

## Disclaimer

This is an educational project, not financial advice. Do not use it for real trading.
