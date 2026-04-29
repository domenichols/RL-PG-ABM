import numpy as np
import matplotlib.pyplot as plt

class GaussianBandit:
    def __init__(self, means, std=1.0): #Defines bandits
        self.means = np.array(means)
        self.k = len(means)
        self.std = std
        self.optimal_mean = np.max(means)
        self.optimal_arm = int(np.argmax(means))

    def pull(self, arm): #Enables pulling a reward from a bandit
        return np.random.normal(self.means[arm], self.std)

    def instant_regret(self, arm): #Enables regret calculation
        return self.optimal_mean - self.means[arm]

def epsilon_first(bandit, N, n_explore):
    k = bandit.k
    counts = np.zeros(k)
    estimates = np.zeros(k)
    cum_regret = np.zeros(N)

    #Exploration phase is a round-robin to ensure each arm is sampled equally
    for t in range(min(n_explore, N)):
        arm = t % k
        reward = bandit.pull(arm)
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]
        cum_regret[t] = (cum_regret[t - 1] if t > 0 else 0) + bandit.instant_regret(arm)

    if n_explore >= N:
        return cum_regret

    #Exploitation phase commits to empirically best arm
    best_arm = int(np.argmax(estimates))
    for t in range(n_explore, N):
        cum_regret[t] = cum_regret[t - 1] + bandit.instant_regret(best_arm)

    return cum_regret

def epsilon_greedy_fixed(bandit, N, epsilon):
    k = bandit.k
    counts = np.zeros(k)
    estimates = np.zeros(k)
    cum_regret = np.zeros(N)

    #Each turn has probability epsilon of choosing a random action, otherwise the greedy action
    for t in range(N):
        arm = (np.random.randint(k) if np.random.random() < epsilon #Compares epsilon to random number in [0,1]
               else int(np.argmax(estimates)))
        reward = bandit.pull(arm)
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]
        cum_regret[t] = (cum_regret[t - 1] if t > 0 else 0) + bandit.instant_regret(arm)

    return cum_regret


def epsilon_greedy_linear(bandit, N, eps_start=1.0, eps_end=0.01, decay_horizon=60):
    k = bandit.k
    counts = np.zeros(k)
    estimates = np.zeros(k)
    cum_regret = np.zeros(N)

    #Each turn has probability epsilon of choosing a random action, otherwise the greedy action
    for t in range(N):
        epsilon = max(eps_end, eps_start - (t / decay_horizon) * (eps_start - eps_end)) #Epsilon decays linearly, clamped at eps_end
        arm = (np.random.randint(k) if np.random.random() < epsilon
               else int(np.argmax(estimates)))
        reward = bandit.pull(arm)
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]
        cum_regret[t] = (cum_regret[t - 1] if t > 0 else 0) + bandit.instant_regret(arm)

    return cum_regret


def epsilon_greedy_exponential(bandit, N, eps_start=1.0, eps_end=0.01, decay_horizon=95):
    k = bandit.k
    counts = np.zeros(k)
    estimates = np.zeros(k)
    cum_regret = np.zeros(N)
    beta = (eps_end / eps_start) ** (1.0 / decay_horizon)

    #Each turn has probability epsilon of choosing a random action, otherwise the greedy action
    for t in range(N):
        epsilon = max(eps_end, eps_start * (beta ** t)) #Epsilon decays exponentially, clamped at eps_end
        arm = (np.random.randint(k) if np.random.random() < epsilon
               else int(np.argmax(estimates)))
        reward = bandit.pull(arm)
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]
        cum_regret[t] = (cum_regret[t - 1] if t > 0 else 0) + bandit.instant_regret(arm)

    return cum_regret


def ucb1(bandit, N):
    k = bandit.k
    counts = np.zeros(k)
    estimates = np.zeros(k)
    cum_regret = np.zeros(N)

    #Play each arm once
    for arm in range(min(k, N)):
        reward = bandit.pull(arm)
        counts[arm] = 1
        estimates[arm] = reward
        cum_regret[arm] = (cum_regret[arm - 1] if arm > 0 else 0) + bandit.instant_regret(arm)

    #Play argmax{Q(a)+sqrt(2ln(n)/n_a)}
    for t in range(k, N):
        ucb_values = estimates + np.sqrt(2.0 * np.log(t + 1) / counts)
        arm = int(np.argmax(ucb_values))
        reward = bandit.pull(arm)
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]
        cum_regret[t] = cum_regret[t - 1] + bandit.instant_regret(arm)

    return cum_regret

#Runs bandits N_RUNS times for strategy evaluation
def monte_carlo(strategy_fn, bandit_factory, N: int, n_runs: int = 500):
    all_runs = np.zeros((n_runs, N))
    for i in range(n_runs):
        bandit = bandit_factory()
        all_runs[i] = strategy_fn(bandit)
    return all_runs.mean(axis=0), all_runs.std(axis=0)

#Hyperparameters
N = 1000          #Total steps
K = 10           #Arms of bandit
N_RUNS = 300      #Number of episodes
RNG_SEED = 42       #Random seed

np.random.seed(RNG_SEED)

#Makes a bandit with random mean and standard deviation = 1
def make_bandit():
    means = np.random.normal(0, 1, K)
    return GaussianBandit(means, std=1.0)

#Optimal hyperparameters from empirical testing
n_explore = 71
opt_eps = 0.06
opt_lin_h = 100
opt_exp_h = 215

#Combines strategies for looping uniformly
strategies = {
    rf"$\epsilon$-First ($n_\epsilon={n_explore / N ** (2/3):.2f} \cdot N^{{2/3}}$)":
        lambda b: epsilon_first(b, N, n_explore),
    rf"Fixed $\epsilon$-Greedy ($\epsilon={opt_eps:.2f}$)":
        lambda b: epsilon_greedy_fixed(b, N, epsilon=opt_eps),
    rf"Linear Decay ($H={opt_lin_h}$)":
        lambda b: epsilon_greedy_linear(b, N, decay_horizon=opt_lin_h),
    rf"Exponential Decay ($H={opt_exp_h}$)":
        lambda b: epsilon_greedy_exponential(b, N, decay_horizon=opt_exp_h),
    r"UCB1":
        lambda b: ucb1(b, N),
}


#Runs strategies
print(f"Running {N_RUNS} Monte Carlo repetitions for each strategy...")
results = {}
for name, fn in strategies.items():
    mean, std = monte_carlo(fn, make_bandit, N, n_runs=N_RUNS)
    results[name] = (mean, std)
    final = mean[-1]
    print(f"  {name:55s}  cumulative regret at T={N}: {final:.2f}")


#Plots cumulative regret over time
fig, ax = plt.subplots(figsize=(8, 5))
steps = np.arange(1, N + 1)
colors = ["tab:orange", "tab:red", "tab:blue", "tab:cyan", "tab:green"]


for (name, (mean, std)), color in zip(results.items(), colors):
    ax.plot(steps, mean, label=name, color=color, linewidth=1.8)

ax.set_title("Cumulative regret over time")
ax.set_xlabel("Step $n$")
ax.set_ylabel("Expected cumulative regret")
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, alpha=0.3)

plt.suptitle(
    f"Exploration-Exploitation Strategies: {K}-armed Gaussian Bandit"
    f" (T={N}, averaged over {N_RUNS} runs)",
    fontsize=11,
)
plt.tight_layout()
plt.show()