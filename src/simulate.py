import numpy as np
import pandas as pd

def simulate_eps_greedy(true_rates, T=4000, epsilon=0.1, seed=42):
    rng = np.random.default_rng(seed)
    n = len(true_rates)
    rewards = np.zeros(T, dtype=int)
    choices = np.zeros(T, dtype=int)
    counts = np.zeros(n, dtype=int)
    values = np.zeros(n, dtype=float)
    for t in range(T):
        if rng.random() < epsilon:
            a = rng.integers(n)
        else:
            a = int(np.argmax(values))
        reward = int(rng.random() < true_rates[a])
        counts[a] += 1
        values[a] += (reward - values[a]) / counts[a]
        rewards[t] = reward
        choices[t] = a
    return rewards, choices, counts, values

def simulate_thompson(true_rates, T=4000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(true_rates)
    rewards = np.zeros(T, dtype=int)
    choices = np.zeros(T, dtype=int)
    counts = np.zeros(n, dtype=int)
    alpha = np.ones(n)
    beta = np.ones(n)
    for t in range(T):
        samples = rng.beta(alpha, beta)
        a = int(np.argmax(samples))
        reward = int(rng.random() < true_rates[a])
        if reward == 1:
            alpha[a] += 1
        else:
            beta[a] += 1
        counts[a] += 1
        rewards[t] = reward
        choices[t] = a
    post_means = alpha / (alpha + beta)
    return rewards, choices, counts, post_means

def run_experiment(true_open_rates=None, T=4000, epsilon=0.1, seed=42):
    if true_open_rates is None:
        true_open_rates = np.array([0.18, 0.13, 0.16, 0.15])
    true_open_rates = np.array(true_open_rates, dtype=float)
    eg_rewards, eg_choices, eg_counts, eg_values = simulate_eps_greedy(true_open_rates, T=T, epsilon=epsilon, seed=seed)
    ts_rewards, ts_choices, ts_counts, ts_means = simulate_thompson(true_open_rates, T=T, seed=seed)
    best_rate = float(np.max(true_open_rates))
    oracle_cum = np.arange(1, T+1) * best_rate
    df = pd.DataFrame({
        "t": np.arange(T),
        "epsilon_greedy_cum_opens": np.cumsum(eg_rewards),
        "thompson_cum_opens": np.cumsum(ts_rewards),
        "oracle_cum": oracle_cum,
        "regret_eps": oracle_cum - np.cumsum(eg_rewards),
        "regret_ts": oracle_cum - np.cumsum(ts_rewards),
        "epsilon_greedy_choice": eg_choices,
        "thompson_choice": ts_choices
    })
    summaries = {
        "eg_counts": eg_counts,
        "ts_counts": ts_counts,
        "eg_values": eg_values,
        "ts_means": ts_means,
        "true_open_rates": true_open_rates
    }
    return df, summaries

if __name__ == "__main__":
    df, sums = run_experiment()
    df.to_csv("data/simulation_results.csv", index=False)
    print("Wrote data/simulation_results.csv")
