# Evolving Neural Networks for Stock Market Prediction (NVDA)

🌐 Language / Język:
- English 
- [Polski](README.pl.md)

This project focuses on finding an optimal trading strategy for NVIDIA (NVDA) stock using a Genetic Algorithm (GA). The algorithm automatically selects neural network architectures, hyperparameters, and the optimal feature set (Feature Selection) for time series forecasting.

---

##   1. Exploratory Data Analysis (EDA) and Data Preparation

Every machine learning project begins with understanding the data. Historical NVDA stock quotes for the period from January 2016 to March 2026 (2,559 trading days) were loaded for the study.

The analysis was conducted in several stages to determine what data to feed into the Genetic Algorithm and neural networks.

### 1.1 Stationarity Analysis (ADF Test)

**The problem with absolute prices:** Visual analysis revealed a pronounced exponential growth in price (Close). The Augmented Dickey-Fuller (ADF) test confirmed the non-stationarity of prices (p-value $\approx$ 0.997). Training neural networks on such data is not viable, as they cannot generalize the trend.

**Transition to logarithmic returns:** Prices were transformed into Log_Returns (logarithmic returns). The ADF test for this variable showed p-value $< 0.001$, confirming the full stationarity of the series. Log_Returns thus became our target variable.

### 1.2 Return Distribution

The return histogram and density plot (KDE) showed that the distribution is not perfectly normal.

The kurtosis was 6.639 (leptokurtic distribution), indicating the presence of "fat tails" — the NVDA market frequently experiences anomalous spikes and crashes that simple linear models cannot handle.

### 1.3 Autocorrelation (ACF and PACF)

The autocorrelation (ACF) and partial autocorrelation (PACF) plots for log-returns showed that significant dependencies disappear after the **10th lag**. The series behaves close to "white noise."

This means there is no benefit to the model looking further back than 10 days — a finding that directly informed the search range for the `seq_len` parameter in the Genetic Algorithm.

### 1.4 Volatility Analysis (ACF of Squared Returns)

The ACF plot of squared returns (Squared Returns) revealed significant positive autocorrelations across multiple lags — a classic indicator of **volatility clustering** (the GARCH effect). This means that periods of high volatility on NVDA statistically tend to follow one another, as do calm periods.

This observation explains why the `Volatility` feature subsequently became one of the most important in elite model genomes: it carries information about the current market regime that is simply not available from the returns themselves.

### 1.5 Feature Relationships and Causality (Granger Causality & Heatmap)

**Correlations:** A weak correlation was observed between Log_Returns and other indicators. Strong multicollinearity was found among trend indicators (e.g., between SMA_10 and SMA_50). We decided to let the GA itself choose which moving average to retain, forming the hypothesis: **SMA_50 would be selected more often than SMA_10** — which was confirmed in the final results (32% vs 26%).

**Granger Causality:** Tests showed very low p-values (significant causality) for RSI, Volatility, and Daily_Range at lags 1–10, making them excellent candidates for inclusion in the model.

### 1.6 Seasonality Analysis (Seasonal Decompose)

A seasonal decomposition of the time series was performed with a period of 21 days (the average number of trading days in a month), along with an additional **cycle test**: the average return for each of the 21 positions in the trading cycle was statistically indistinguishable from zero.

Taken together, these results confirm that seasonality in NVDA stock is weakly expressed and does not provide a reliable foundation for trading strategies.

### EDA Conclusions

- Use **Log_Returns** as the target variable due to its stationarity.
- Build a pool of "effective features" for the Genetic Algorithm: `['Log_Returns', 'Volume_Change', 'RSI', 'SMA_50', 'Volatility', 'Momentum', 'Log_Intraday_Return', 'Daily_Range']`.
- Constrain the `seq_len` search range to ~10–30 days, based on ACF/PACF findings.
- Initially, raw OHLC prices were strictly excluded from the search space based on their non-stationarity (this decision was revised in Phase 2.0).

---

##  2. Architectural Decisions and Project Evolution

During the development of the hybrid system (GA + Deep Learning), we progressed from basic metrics to research-level quality, encountering several classic "traps" of algorithmic trading.

### Problem 1: Non-Financial Metric (RMSE)

**Symptoms:** Initially, our Genetic Algorithm evaluated individuals using a custom fitness function based on regression error and a penalty for the number of features:

$Fitness = \frac{1}{RMSE} + 0.2 \cdot \left(1 - \frac{num\_features}{total\_features}\right)$

**Cause:** Neural networks excelled at minimizing RMSE and reducing the number of features, but in real trading, "lower error" does not always mean "higher profit." A model could make a single mistake on a massive drop and wipe out the entire deposit.

**Solution:** We completely abandoned RMSE as the primary metric and switched to Sharpe Ratio (risk-adjusted return). Fitness is now computed through a simulation of real trades (Backtesting), and only algorithms that generate stable returns survive.

### Problem 2: Population Extinction (Monoculture) and Local Optima

**Symptoms:** In the early stages, the neural network population degenerated catastrophically fast. The entire Genetic Algorithm immediately collapsed into a local minimum: all individuals adopted a single simple architecture (MLP) and used an identical feature set.

**Solution:**
1. Introduction of **Speciation** (division into species: MLP, LSTM, RNN, LNN evolve in their own "tribes") and **Novelty Search** (rewarding individuals for a unique feature set).
2. Raw OHLC features were reintroduced into the dataset — rather than hard-removing them upfront, we allowed the evolutionary process to independently discover that they do not contribute and filter them out naturally.

### Problem 3: The "Holy Grail" Illusion (Data Leakage)

**Symptoms:** The algorithm found "brilliant" models with an anomalous Sharpe Ratio > 130.

**Cause:** Applying MinMaxScaler to the entire dataset (including the target variable Log_Returns) compressed negative and positive returns into a strictly positive range [0, 1]. Neural networks "gamed" the metric: by always outputting a value > 0, they always held a "LONG" position in the bullish NVDA market and never incurred losses.

**Solution:** Strict architectural isolation of the target variable (Log_Returns) from the scaler. Models began receiving honest negative values during market downturns.

### Problem 4: Catastrophic Overfitting (Memorization)

**Symptoms:** In later stages, the algorithm began producing enormous recurrent networks (up to 83,000 parameters). The networks literally memorized the entire historical price chart, completely failing on unseen data (Walk-Forward).

**Solution:** Transition to "micro-architectures." Layer dimensionality was strictly capped (maximum 2 layers of 4–32 neurons). Models no longer had sufficient capacity to memorize, forcing them to discover genuine, generalizable market patterns.

### Problem 5: Computational Bottleneck

**Symptoms:** Training thousands of neural networks within a cross-validation cycle took many hours on CPU.

**Solution:** Migration of the pipeline to GPU (CUDA). The entire dataset is loaded into the GPU's VRAM once, and a ThreadPoolExecutor — bypassing Python's GIL — was introduced for parallel training of multiple networks simultaneously. Evolution accelerated by an order of magnitude.

---

## 3. Final Results and Analysis

Following cross-validation and a stable run of 100 generations on GPU, the genetic algorithm produced results with a clear financial logic. The final report confirms the hypotheses formulated during the EDA phase.

### 3.1 Feature Survival Rate

Analysis of the elite models' genomes (top 10% of the population) identifies the features that drive sustainable profitability in the stock market. The full survival picture is presented in Figure 1 and Table 1.

>   **Figure 1.** *Feature Survival Rate: frequency of feature presence in elite individual genomes (Top 10%).*
> ![final_research_report_pages-to-jpg-0004](https://github.com/user-attachments/assets/ab2f44c9-5319-411f-8cfd-29f29bc87d27)


**Table 1.** *Feature survival rate in elite model genomes (Top 10%).*

| Feature | Survival Rate | Description |
|---|---|---|
| RSI | 84.0% | Overbought/oversold indicator |
| Volume_Change | 80.0% | Trading volume change |
| Daily_Range | 77.0% | Intraday volatility (High − Low) |
| High | 67.0% | Daily high price |
| Log_Returns | 57.5% | Logarithmic returns |
| Volume | 51.5% | Absolute trading volume |
| Open | 49.5% | Opening price |
| Volatility | 47.5% | Rolling volatility |
| Log_Intraday | 37.0% | Logarithm of intraday range |
| Close | 36.0% | Closing price |
| Low | 33.5% | Daily low price |
| SMA_50 | 32.0% | Simple moving average (50 days) |
| SMA_10 | 26.0% | Simple moving average (10 days) |
| Momentum | 22.0% | Price momentum |

**RSI (84.0%)** — the undisputed selection leader. The Relative Strength Index proved to be the most reliable predictor of short-term price reversals.

**Volume_Change (80.0%)** — the algorithm systematically leveraged volume spikes to confirm price impulses.

**Daily_Range (77.0%)** — intraday volatility (High − Low) served as a key indicator of market regime.

Notably, raw price data (Open, Close, Low) survived in only 33–49% of genomes, while High showed somewhat higher survival at 67%. Nevertheless, the global optimum completely excluded all absolute price series, empirically confirming the advantage of stationary indicators over non-stationary level variables in time series forecasting tasks.

### 3.2 Architecture Comparison (MLP vs RNN vs LSTM vs LNN)

>   **Figure 2.** *Architecture evolution: survival of model types in the population elite (Top 25%) across generations.*
> ![final_research_report_pages-to-jpg-0002](https://github.com/user-attachments/assets/f9abca8e-9dd5-4f5f-9e0d-4254df7ecbcf)


The dynamics of architectural selection (Figure 2) demonstrate a clear differentiation among the four model classes.

**MLP** offered high training speed but is fundamentally incapable of capturing temporal dependencies between observations.

**LSTM** showed a tendency to overfit on market noise due to the excessive capacity of its gating mechanism.

**RNN (winner)** — the simple recurrent network proved to be the optimal compromise. The hidden state provides contextual memory, while the limited parametric capacity prevents memorization of random fluctuations in the NVDA time series.

### 3.3 Memory Window and Prediction Horizon (seq_len vs horizon)

>   **Figure 3.** *Density map: distribution of profitable strategies in the (seq_len, horizon) space. Red dots mark the Top-10 models.*
> ![final_research_report_pages-to-jpg-0003](https://github.com/user-attachments/assets/12c85c4c-6d3e-44ee-a77a-3c5c01b7787d)


The density map of profitable strategies (Figure 3) reveals a heterogeneous distribution of viable configurations in the hyperparameter space. The highest concentration of successful models is found around `seq_len ≈ 10–15 days` with a prediction horizon of `horizon = 4–5 days`.

Notably, the global optimum (`seq_len = 29`, `horizon = 4`) lies on the periphery of the main cluster, in a zone of relatively low density. This indicates that the found solution is a non-trivial local extremum, discovered thanks to the genetic algorithm's ability to explore sparse regions of the search space.

Overall, the NVDA market proved insufficiently regular for reliable single-day forecasting (`horizon = 1`). Most profitable strategies follow the swing-trading paradigm: a deep historical window (20–30 days) for context extraction and a forecast 2–5 days ahead.

### 3.4 Global Optimum: Best Model Characteristics

The global optimum was found in **generation 17** (individual #16). Full characteristics are listed in Table 2.

**Table 2.** *Global optimum model characteristics.*

| Parameter | Value |
|---|---|
| Model type | RNN |
| Number of layers | 1 (hidden) |
| Neurons per layer | 32 |
| Total parameters | 1,281 |
| Learning Rate | 0.001840 |
| Epochs (Walk-Forward) | 23 |
| Memory window (seq_len) | 29 days |
| Prediction horizon | t + 4 days |
| **Sharpe Ratio** | **11.8969** |
| **RMSE** | **0.027556** |

The micro-architecture of the found model — just 1,281 trainable parameters — is a direct consequence of the constraints introduced in the pipeline. A network of such limited capacity is physically incapable of memorizing noise patterns; it is therefore forced to extract stable, repeatable dependencies from the data.

**Feature DNA:** Log_Returns, Volatility, Momentum, Log_Intraday, Daily_Range — exclusively stationary metrics, consistent with the theoretical requirements for input variables of autoregressive models.

>  **Figure 4.** *Evolution progress: Sharpe Ratio dynamics (Max, Mean, Median) across 100 generations.*
![final_research_report_pages-to-jpg-0001](https://github.com/user-attachments/assets/00890625-fc3b-40ef-b5cc-6cf7020f50b1)


---

## Conclusion

This study demonstrates the effectiveness of the genetic algorithm not only as a hyperparameter tuning tool, but also as an independent feature selector in financial forecasting tasks.

Imposing strict constraints on model parametric capacity and enforcing rigorous temporal isolation of training and test sets made it possible to mitigate overfitting and obtain a robust micro neural network with a Sharpe Ratio of 11.8969. The identified feature set — RSI, Volume_Change, Daily_Range, and logarithmic return derivatives — can be regarded as an empirically validated signal base for trading systems on assets with a similar volatility profile.

