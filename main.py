import matplotlib
matplotlib.use('TkAgg')
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#data
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
data = yf.download(tickers, start="2020-01-01", end="2026-01-01")
data = data['Close']

weights = np.array([0.2,0.2,0.2,0.2,0.2])
returns = data.pct_change().dropna()
portfolio_returns = returns.dot(weights)

# Historical VaR
VaR_95_hist = portfolio_returns.quantile(0.05)
VaR_99_hist = portfolio_returns.quantile(0.01)

# Parametric (Variance-Covariance) VaR
mean_return = portfolio_returns.mean()
std_return = portfolio_returns.std()
VaR_95_param = mean_return - 1.65 * std_return
VaR_99_param = mean_return - 2.33 * std_return

# Monte Carlo VaR
simulated_returns = np.random.normal(mean_return, std_return, 100000)
VaR_95_mc = np.percentile(simulated_returns, 5)
VaR_99_mc = np.percentile(simulated_returns, 1)


#stress testing
stress_scenarios = [-0.05, -0.1, -0.2]  # 5%, 10%, 20% drop in all assets
stress_losses = [portfolio_returns.mean() + sum(weights*sc) for sc in stress_scenarios]

#visualization
plt.figure(figsize=(10,5))
plt.plot(portfolio_returns.cumsum(), label='Portfolio Cumulative Returns')
plt.axhline(VaR_95_hist, color='r', linestyle='--', label='VaR 95%')
plt.axhline(VaR_99_hist, color='orange', linestyle='--', label='VaR 99%')
plt.title('Portfolio Risk Analysis')
plt.legend()
plt.show()

#Display Results
print("Historical VaR 95%:", VaR_95_hist)
print("Historical VaR 99%:", VaR_99_hist)
print("Parametric VaR 95%:", VaR_95_param)
print("Parametric VaR 99%:", VaR_99_param)
print("Monte Carlo VaR 95%:", VaR_95_mc)
print("Monte Carlo VaR 99%:", VaR_99_mc)
print("Stress Losses for scenarios [-5%, -10%, -20%]:", stress_losses)