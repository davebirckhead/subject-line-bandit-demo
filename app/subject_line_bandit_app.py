import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Subject Line Bandit", layout="wide")
st.title("Subject Line Optimizer — Multi-Armed Bandits")
st.markdown("Simulate subject line optimization with **Thompson Sampling** or **Epsilon-Greedy**.")

default_arms = [
    "⏰ Don't miss today’s deal",
    "You left something in your cart",
    "Exclusive 10% off—today only",
    "Free shipping on your next order"
]

with st.sidebar:
    st.header("Configuration")
    algo = st.selectbox("Algorithm", ["Thompson Sampling", "Epsilon-Greedy"])
    T = st.slider("Impressions to Simulate", min_value=500, max_value=20000, value=5000, step=500)
    epsilon = st.slider("ε (for ε-greedy)", min_value=0.01, max_value=0.5, value=0.1, step=0.01)
    n_arms = st.number_input("Number of Subject Lines", min_value=2, max_value=8, value=4)
    st.caption("Enter subject lines and their (hidden) true open rates")

subjects, true_rates = [], []
for i in range(int(n_arms)):
    c1, c2 = st.columns([2,1])
    with c1:
        s = st.text_input(f"Subject Line {i+1}", value=default_arms[i] if i < len(default_arms) else f"Variant {i+1}")
    with c2:
        r = st.number_input(f"True OR {i+1}", min_value=0.0, max_value=1.0, value=float(0.12 + 0.02*i), step=0.001, format="%.3f")
    subjects.append(s)
    true_rates.append(r)

true_rates = np.array(true_rates, dtype=float)
n_arms = len(subjects)

def simulate_eps_greedy(true_rates, T, epsilon):
    n = len(true_rates)
    rewards = np.zeros(T, dtype=int)
    choices = np.zeros(T, dtype=int)
    counts = np.zeros(n, dtype=int)
    values = np.zeros(n, dtype=float)
    for t in range(T):
        if np.random.rand() < epsilon:
            a = np.random.randint(n)
        else:
            a = np.argmax(values)
        reward = int(np.random.rand() < true_rates[a])
        counts[a] += 1
        values[a] += (reward - values[a]) / counts[a]
        rewards[t] = reward
        choices[t] = a
    return rewards, choices, counts, values

def simulate_thompson(true_rates, T):
    n = len(true_rates)
    rewards = np.zeros(T, dtype=int)
    choices = np.zeros(T, dtype=int)
    counts = np.zeros(n, dtype=int)
    alpha = np.ones(n)
    beta = np.ones(n)
    for t in range(T):
        samples = np.random.beta(alpha, beta)
        a = int(np.argmax(samples))
        reward = int(np.random.rand() < true_rates[a])
        if reward == 1:
            alpha[a] += 1
        else:
            beta[a] += 1
        counts[a] += 1
        rewards[t] = reward
        choices[t] = a
    post_means = alpha / (alpha + beta)
    return rewards, choices, counts, post_means

run = st.button("Run Simulation")

if run:
    if algo == "Epsilon-Greedy":
        rewards, choices, counts, estimates = simulate_eps_greedy(true_rates, T, epsilon)
        label_est = "ε-greedy estimate"
        extra = estimates
    else:
        rewards, choices, counts, post_means = simulate_thompson(true_rates, T)
        label_est = "TS posterior mean"
        extra = post_means

    cum_rewards = np.cumsum(rewards)
    best = np.max(true_rates)
    oracle = np.arange(1, T+1) * best
    regret = oracle - cum_rewards

    st.subheader("Results")
    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots()
        ax1.plot(cum_rewards, label="Cumulative opens")
        ax1.plot(oracle, linestyle="--", label="Oracle (best arm)")
        ax1.set_xlabel("Impressions"); ax1.set_ylabel("Cumulative opens")
        ax1.set_title("Cumulative Opens Over Time")
        ax1.legend(); st.pyplot(fig1)
    with c2:
        fig2, ax2 = plt.subplots()
        ax2.plot(regret, label="Cumulative regret")
        ax2.set_xlabel("Impressions"); ax2.set_ylabel("Regret")
        ax2.set_title("Regret vs. Oracle")
        ax2.legend(); st.pyplot(fig2)

    fig3, ax3 = plt.subplots()
    idx = np.arange(n_arms)
    ax3.bar(idx, counts)
    ax3.set_xticks(idx); ax3.set_xticklabels([str(i+1) for i in idx])
    ax3.set_xlabel("Subject Line (ID)"); ax3.set_ylabel("Impressions allocated")
    ax3.set_title("Traffic Allocation"); st.pyplot(fig3)

    fig4, ax4 = plt.subplots()
    ax4.scatter(np.arange(n_arms), true_rates, label="True open rate")
    ax4.scatter(np.arange(n_arms), extra, marker="x", label=label_est)
    ax4.set_xticks(np.arange(n_arms)); ax4.set_xticklabels([str(i+1) for i in range(n_arms)])
    ax4.set_xlabel("Subject Line (ID)"); ax4.set_ylabel("Open rate")
    ax4.set_title("Estimated vs. True Open Rates"); ax4.legend(); st.pyplot(fig4)

    st.markdown("### Subject Lines")
    for i, s in enumerate(subjects):
        st.write(f"**{i+1}.** {s}")
    st.caption("Tip: In a real system, the 'true rate' is unknown and learned online; here it's just for simulation.")

st.markdown("---")
st.markdown("**How this demonstrates recursive ML**: The policy continuously updates from outcomes (opens), reallocating traffic toward better-performing variants over time.")
