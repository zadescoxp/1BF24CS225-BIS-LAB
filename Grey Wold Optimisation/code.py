
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# Configuration
stocks = ["RELIANCE.NS", "TCS.NS", "INFY.NS",
          "HDFCBANK.NS", "ICICIBANK.NS"]

capital = 100000
risk_free_rate = 0.06
num_wolves = 50
num_iterations = 200

rng = np.random.default_rng(42)

# Download historical market data
data = yf.download(
    stocks, period="3y",
    auto_adjust=True,
    progress=False
)["Close"]

data = data[stocks].dropna()

# Calculate annualized returns and covariance
returns = data.pct_change().dropna()
mean_returns = returns.mean().values * 252
cov_matrix = returns.cov().values * 252

num_assets = len(stocks)


# Normalize portfolio weights
def normalize(weights):
    weights = np.clip(weights, 0, 1)

    if weights.sum() == 0:
        return np.ones(num_assets) / num_assets

    return weights / weights.sum()


# Objective function: Sharpe Ratio
def fitness(weights):
    portfolio_return = weights @ mean_returns

    portfolio_risk = np.sqrt(
        weights.T @ cov_matrix @ weights
    )

    if portfolio_risk <= 1e-12:
        return -np.inf

    return (
        portfolio_return - risk_free_rate
    ) / portfolio_risk


# Grey Wolf Optimization
def grey_wolf_optimizer():

    # Initialize wolf population
    wolves = rng.dirichlet(
        np.ones(num_assets), size=num_wolves
    )

    best_score = -np.inf
    best_weights = None
    convergence = []

    for iteration in range(num_iterations):

        # Evaluate fitness
        scores = np.array([
            fitness(wolf) for wolf in wolves
        ])

        # Identify Alpha, Beta and Delta
        ranked = np.argsort(scores)[::-1]

        alpha = wolves[ranked[0]].copy()
        beta = wolves[ranked[1]].copy()
        delta = wolves[ranked[2]].copy()

        if scores[ranked[0]] > best_score:
            best_score = scores[ranked[0]]
            best_weights = alpha.copy()

        convergence.append(best_score)

        # Exploration-exploitation parameter
        a = 2 * (1 - iteration / (num_iterations - 1))

        new_wolves = wolves.copy()

        for i in range(num_wolves):

            positions = []

            for leader in [alpha, beta, delta]:

                r1 = rng.random(num_assets)
                r2 = rng.random(num_assets)

                A = 2 * a * r1 - a
                C = 2 * r2

                D = np.abs(C * leader - wolves[i])

                X = leader - A * D

                positions.append(X)

            # Update wolf position
            new_wolves[i] = normalize(
                np.mean(positions, axis=0)
            )

        # Preserve the best solution
        new_wolves[0] = best_weights.copy()

        wolves = new_wolves

    return best_weights, best_score, convergence


# Run optimization
weights, sharpe_ratio, convergence = grey_wolf_optimizer()

# Calculate portfolio performance
expected_return = weights @ mean_returns

portfolio_risk = np.sqrt(
    weights.T @ cov_matrix @ weights
)

# Display optimal allocation
allocation = pd.DataFrame({
    "Stock": stocks,
    "Weight (%)": weights * 100,
    "Investment (INR)": weights * capital
})

print("\nOPTIMAL PORTFOLIO ALLOCATION")
print(allocation.round(2).to_string(index=False))

print("\nPORTFOLIO PERFORMANCE")
print(f"Total Capital: Rs. {capital:,.2f}")
print(f"Expected Annual Return: {expected_return:.2%}")
print(f"Annual Volatility: {portfolio_risk:.2%}")
print(f"Sharpe Ratio: {sharpe_ratio:.4f}")

print(
    f"Expected Annual Profit: "
    f"Rs. {capital * expected_return:,.2f}"
)

# Portfolio allocation chart
plt.figure(figsize=(8, 6))
plt.pie(weights, labels=stocks, autopct="%1.1f%%")
plt.title("Optimal Portfolio Allocation using GWO")
plt.show()

# Convergence chart
plt.figure(figsize=(10, 5))
plt.plot(convergence)
plt.xlabel("Iteration")
plt.ylabel("Best Sharpe Ratio")
plt.title("Grey Wolf Optimization Convergence")
plt.grid(True)
plt.show()
