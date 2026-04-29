import numpy as np
import math
import juliacall
import gymnasium as gym
from juliacall import Main as jl
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os
_PATHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Paths')
print("Running CTDE evaluation...")

#Number of RL agents (matches trained CTDE models)
n_agents = 5

class SimpleCats(gym.Env):
    def __init__(self, n_agents=1):
        self.W, self.F, self.N = 1000, 10, 4
        self.params = {
            "W": self.W, "F": self.F, "N": self.N, "init_price": 1.0,
            "z_c": 5, "z_k": 2, "z_e": 5, "xi": 0.96, "chi": 0.05,
            "q_adj": 0.9, "p_adj": 0.1, "mu": 1.2, "eta": 0.03, "Iprob": 0.25,
            "phi": 0.002, "theta": 0.05, "delta": 0.5, "alpha": 0.66667,
            "k": 0.33333, "div": 0.2, "barX": 0.85, "inventory_depreciation": 0.3,
            "b1": -15, "b2": 13, "b_k1": -5, "b_k2": 5, "interest_rate": 0.01,
            "subsidy": 0, "maastricht": 0.0, "target_deficit": 0.01, "tax_rate": 0.0,
            "wage_update_up": 0.1, "wage_update_down": 0.01, "u_target": 0.1,
            "wb": 1.0,
            "tax_rate_d": 0.0, "r_f": 0.01, "E_threshold_scale": 0
        }
        self.n_agents = n_agents
        jl.seval("using ABCredit, Serialization, Random")
        self.master_model = jl.ABCredit.initialise_model(self.W, self.F, self.N,
                                                         juliacall.convert(T=jl.seval("Dict{Symbol, Real}"),
                                                                           x=self.params))
        for _ in range(500): self._run_model_logic(self.master_model, [], burnin=True)
        self.reset()

    def reset(self):
        self.model = jl.deepcopy(self.master_model)
        jl.Random.seed_b(np.random.randint(0, 1000000))
        self.c_firms = self.model.consumption_firms
        return self._get_obs()

    def _get_obs(self):
        eps = 1e-8
        obs = []
        for i in range(self.n_agents):
            f = self.c_firms[i]
            log_stock_ratio = math.log(float(f.Y_prev) + eps) - math.log(float(f.Yd) + eps)
            log_price_ratio = math.log(float(f.P) + eps) - math.log(float(self.model.agg.price) + eps)
            obs.append([log_stock_ratio, log_price_ratio])
        return np.array(obs, dtype=np.float32)

    def _run_model_logic(self, target_model, actions, burnin=False):
        c_firms, k_firms = target_model.consumption_firms, target_model.capital_firms
        prev_demands = [float(f.De) for f in c_firms[:self.n_agents]]
        prev_prices = [float(f.P) for f in c_firms[:self.n_agents]]
        jl.ABCredit.reset_gov_and_banking_variables_b(target_model)
        jl.ABCredit.set_bond_interest_rate_b(target_model.gov, target_model)

        if burnin or not actions:
            jl.ABCredit.firms_decide_price_quantity_b(c_firms, target_model)
        else:
            jl.ABCredit.firms_decide_price_quantity_b(c_firms, target_model)
            market_price = float(target_model.agg.price)
            for i, action_pair in enumerate(actions):
                c_firms[i].De = max(self.params["alpha"], prev_demands[i] * action_pair[0])
                c_firms[i].P = min(max(0.01, prev_prices[i] * action_pair[1]), 5.0 * market_price)

        jl.ABCredit.firms_decide_price_quantity_b(k_firms, target_model)
        jl.ABCredit.firms_decide_investment_b(c_firms, target_model)
        jl.ABCredit.firms_decide_labour_b(c_firms, target_model)
        jl.ABCredit.firms_decide_labour_b(k_firms, target_model)
        jl.ABCredit.firms_get_credit_b(c_firms, target_model)
        jl.ABCredit.firms_get_credit_b(k_firms, target_model)
        jl.ABCredit.firms_fire_workers_b(c_firms, target_model)
        jl.ABCredit.firms_fire_workers_b(k_firms, target_model)
        jl.ABCredit.workers_search_job_b(target_model.workers, target_model)
        jl.ABCredit.firms_produce_b(c_firms, target_model)
        jl.ABCredit.firms_produce_b(k_firms, target_model)
        jl.ABCredit.capital_goods_market_b(c_firms, k_firms, target_model)
        jl.ABCredit.gov_adjusts_subsidy_b(target_model.gov, target_model)
        jl.ABCredit.workers_get_paid_b(target_model.workers, target_model)
        jl.ABCredit.households_find_cons_budget_b(jl.cat(target_model.workers, c_firms, k_firms, dims=1), target_model)
        jl.ABCredit.consumption_goods_market_b(jl.cat(target_model.workers, c_firms, k_firms, dims=1), c_firms, target_model)
        jl.ABCredit.firms_accounting_b(c_firms, target_model)
        jl.ABCredit.firms_accounting_b(k_firms, target_model)
        jl.ABCredit.update_tracking_variables_b(target_model)
        jl.ABCredit.firms_go_bankrupt_b(c_firms, k_firms, target_model)
        jl.ABCredit.bank_accounting_b(target_model.bank, target_model)
        jl.ABCredit.gov_accounting_b(target_model.gov, target_model)
        jl.ABCredit.adjust_wages_b(target_model)
        target_model.agg.timestep += 1

    def _compute_profit(self, f):
        dep = self.params["eta"] * float(f.Y_prev) / self.params["k"]
        dep_denom = float(f.K) + dep - float(f.investment)
        dep_value = dep * float(f.capital_value) / dep_denom if abs(dep_denom) > 1e-8 else 0.0
        revenue = float(f.P) * float(f.Q)
        profit = revenue - float(f.wages) - float(f.interests) - dep_value
        return profit * self.params["init_price"] / max(float(self.model.agg.price), 1e-8)

    def step(self, actions, is_warmup=False):
        self._run_model_logic(self.model, actions, burnin=is_warmup)

        agent_profits = [self._compute_profit(self.c_firms[i]) for i in range(self.n_agents)]
        agent_sold = [float(self.c_firms[i].Q) for i in range(self.n_agents)]
        agent_unmet = [max(0.0, float(self.c_firms[i].Yd - self.c_firms[i].Q)) for i in range(self.n_agents)]

        h_profits = [self._compute_profit(hf) for hf in self.c_firms[self.n_agents:]]
        avg_h_profit = np.mean(h_profits)

        return self._get_obs(), agent_profits, avg_h_profit, agent_sold, agent_unmet


#Actor class (matches CTDE training architecture)
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                 nn.Linear(64, action_dim))
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def get_action_eval(self, obs):
        #Deterministic mean action for evaluation
        with torch.no_grad():
            state = torch.FloatTensor(obs)
            return self.net(state)


#Load actor models (central critic not used at execution)
env = SimpleCats(n_agents=n_agents)
actors = []
for i in range(n_agents):
    path = os.path.join(_PATHS, f"CTDEPPO_{i}.pth")
    actor = Actor(state_dim=2, action_dim=2)
    actor.load_state_dict(torch.load(path))
    actor.eval()
    actors.append(actor)
    print(f"Loaded actor {i} from {path}")

obs_all = env.reset()

#Per-agent data dicts
agent_data = [
    {
        "agent_profit": [], "market_profit": [], "agent_price": [], "market_price": [],
        "sold": [], "unmet": [], "De": [], "workers": [], "capital": [], "K_dem": [],
        "prod_mult": [], "price_mult": [], "margin": [],
    }
    for _ in range(n_agents)
]
#Aggregate data for comparison plots
agg_data = {
    "market_price": [],
    "avg_rl_profit": [],
    "market_profit": [],
    "price_std": [],
    "avg_h_sold": [],
    "avg_h_price": [],
    "avg_h_markup": [],
}

T = 500
for t in range(T):
    is_warm = (t < 15)

    #Decentralised execution (each actor uses local obs)
    raw_actions = [actors[i].get_action_eval(obs_all[i]) for i in range(n_agents)]
    mapped = [torch.sigmoid(a).numpy() * 0.4 + 0.8 for a in raw_actions]
    prod_mults = [float(m[0]) for m in mapped]
    price_mults = [float(m[1]) for m in mapped]

    act = [] if is_warm else [(prod_mults[i], price_mults[i]) for i in range(n_agents)]
    next_obs_all, profits, avg_h, solds, unmets = env.step(act, is_warmup=is_warm)

    market_price = float(env.model.agg.price)
    agent_prices = [float(env.c_firms[i].P) for i in range(n_agents)]

    for i in range(n_agents):
        f = env.c_firms[i]
        d = agent_data[i]
        d["agent_profit"].append(profits[i])
        d["market_profit"].append(avg_h)
        d["agent_price"].append(agent_prices[i])
        d["market_price"].append(market_price)
        d["sold"].append(solds[i])
        d["unmet"].append(unmets[i])
        d["De"].append(float(f.De))
        d["workers"].append(float(f.Leff))
        d["capital"].append(float(f.K))
        d["K_dem"].append(float(f.K_dem))
        d["prod_mult"].append(prod_mults[i] if not is_warm else 1.0)
        d["price_mult"].append(price_mults[i] if not is_warm else 1.0)
        #Markup = price - unit cost
        dep = env.params["eta"] * float(f.Y_prev) / env.params["k"]
        dep_denom = float(f.K) + dep - float(f.investment)
        dep_value = dep * float(f.capital_value) / dep_denom if abs(dep_denom) > 1e-8 else 0.0
        total_cost = float(f.wages) + float(f.interests) + dep_value
        y_prev = float(f.Y_prev)
        unit_cost = total_cost / y_prev if y_prev > 0 else float('nan')
        margin = float(f.P) - unit_cost
        d["margin"].append(margin)

    agg_data["market_price"].append(market_price)
    agg_data["avg_rl_profit"].append(np.mean(profits))
    agg_data["market_profit"].append(avg_h)
    agg_data["price_std"].append(np.std(agent_prices))
    avg_h_sold = np.mean([float(hf.Q) for hf in env.c_firms[n_agents:]])
    agg_data["avg_h_sold"].append(avg_h_sold)
    avg_h_price = np.mean([float(hf.P) for hf in env.c_firms[n_agents:]])
    agg_data["avg_h_price"].append(avg_h_price)
    h_markups = []
    for hf in env.c_firms[n_agents:]:
        h_dep = env.params["eta"] * float(hf.Y_prev) / env.params["k"]
        h_dep_denom = float(hf.K) + h_dep - float(hf.investment)
        h_dep_val = h_dep * float(hf.capital_value) / h_dep_denom if abs(h_dep_denom) > 1e-8 else 0.0
        h_y_prev = float(hf.Y_prev)
        if h_y_prev > 0:
            h_unit_cost = (float(hf.wages) + float(hf.interests) + h_dep_val) / h_y_prev
            h_markups.append(float(hf.P) - h_unit_cost)
    agg_data["avg_h_markup"].append(np.mean(h_markups) if h_markups else float('nan'))

    obs_all = next_obs_all

print("Episode complete. Plotting...")

#Plotting - handled by Claude

x = range(T)

def ma(series, window=20):
    return np.convolve(series, np.ones(window)/window, mode='valid')

def ma_x(series, window=20):
    return range(window - 1, len(series))


agent_colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12']

fig, ax = plt.subplots(figsize=(6, 4))
for i in range(n_agents):
    d = agent_data[i]
    col = agent_colors[i % len(agent_colors)]
    ax.plot(x, d["agent_profit"], color=col, alpha=0.15)
    ax.plot(list(ma_x(d["agent_profit"])), ma(d["agent_profit"]), color=col, label=f'Agent {i} (MA20)')
ax.plot(x, agg_data["avg_rl_profit"], color='black', alpha=0.2)
ax.plot(list(ma_x(agg_data["avg_rl_profit"])), ma(agg_data["avg_rl_profit"]), color='black', label='RL Avg (MA20)', linewidth=2)
ax.plot(list(ma_x(agg_data["market_profit"])), ma(agg_data["market_profit"]), color='#e67e22', label='Heuristic Avg (MA20)', linestyle='--')
ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
ax.set_title("CTDE: Profit — All RL Agents vs Heuristic")
ax.set_xlabel("Step")
ax.set_ylabel("Profit")
ax.legend()
fig.tight_layout()
plt.show()


agg_price_cap = 1.2 * max(agg_data["avg_h_price"])
fig, ax = plt.subplots(figsize=(6, 4))
for i in range(n_agents):
    d = agent_data[i]
    col = agent_colors[i % len(agent_colors)]
    ax.plot(x, d["agent_price"], color=col, alpha=0.6, label=f'Agent {i}')
ax.plot(x, agg_data["market_price"], color='#2c3e50', label='Market Price', linestyle='--', linewidth=2)
ax.plot(x, agg_data["avg_h_price"], color='#e67e22', label='Heuristic Avg Price', linestyle=':', linewidth=2)
ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
ax.set_ylim(top=agg_price_cap)
ax.set_title("CTDE: Prices — All RL Agents vs Market")
ax.set_xlabel("Step")
ax.set_ylabel("Price")
ax.legend()
fig.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, agg_data["price_std"], color='#9b59b6', alpha=0.3)
ax.plot(list(ma_x(agg_data["price_std"])), ma(agg_data["price_std"]), color='#9b59b6', label='Price Std Dev (MA20)')
ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
ax.set_title("CTDE: Price Convergence Among RL Agents (Std Dev)")
ax.set_xlabel("Step")
ax.set_ylabel("Std Dev")
ax.legend()
fig.tight_layout()
plt.show()


total_workers = [sum(agent_data[i]["workers"][t] for i in range(n_agents)) for t in range(T)]
fig, ax = plt.subplots(figsize=(6, 4))
for i in range(n_agents):
    col = agent_colors[i % len(agent_colors)]
    ax.plot(x, agent_data[i]["workers"], color=col, alpha=0.4, label=f'Agent {i}')
ax.plot(x, total_workers, color='black', linewidth=2, label='Total (all RL agents)')
ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
ax.set_title("CTDE: Total Workers Across RL Agents")
ax.set_xlabel("Step")
ax.set_ylabel("Workers")
ax.legend()
fig.tight_layout()
plt.show()


avg_rl_sold = [np.mean([agent_data[i]["sold"][t] for i in range(n_agents)]) for t in range(T)]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, avg_rl_sold, color='#3498db', alpha=0.25)
ax.plot(list(ma_x(avg_rl_sold)), ma(avg_rl_sold), color='#3498db', label='RL Agents Avg Sold (MA20)')
ax.plot(x, agg_data["avg_h_sold"], color='#e67e22', alpha=0.25)
ax.plot(list(ma_x(agg_data["avg_h_sold"])), ma(agg_data["avg_h_sold"]), color='#e67e22', label='Heuristic Avg Sold (MA20)', linestyle='--')
ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
ax.set_title("CTDE: Avg Goods Sold — RL Agents vs Heuristic")
ax.set_xlabel("Step")
ax.set_ylabel("Quantity Sold")
ax.legend()
fig.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(6, 4))
for i in range(n_agents):
    col = agent_colors[i % len(agent_colors)]
    m_arr = np.array(agent_data[i]["margin"], dtype=float)
    ma_m = [np.nanmean(m_arr[max(0, t-19):t+1]) for t in range(len(m_arr))]
    ax.plot(x, m_arr, color=col, alpha=0.12)
    ax.plot(x, ma_m, color=col, label=f'Agent {i} (MA20)')
h_arr = np.array(agg_data["avg_h_markup"], dtype=float)
ma_h = [np.nanmean(h_arr[max(0, t-19):t+1]) for t in range(len(h_arr))]
ax.plot(x, h_arr, color='#e67e22', alpha=0.2)
ax.plot(x, ma_h, color='#e67e22', linestyle='--', label='Heuristic Avg (MA20)', linewidth=2)
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
all_ma_vals = []
for i in range(n_agents):
    m_arr = np.array(agent_data[i]["margin"], dtype=float)
    all_ma_vals += [np.nanmean(m_arr[max(0, t-19):t+1]) for t in range(len(m_arr))]
all_ma_vals += list(ma_h)
_markup_max = np.nanmax(all_ma_vals) if len(all_ma_vals) > 0 else None
if _markup_max and _markup_max > 0:
    ax.set_ylim(top=1.2 * _markup_max)
ax.set_title("CTDE: Markup — Price - Unit Cost (All Agents)")
ax.set_xlabel("Step")
ax.set_ylabel("Markup")
ax.legend()
fig.tight_layout()
plt.show()


total_rl_profits = [sum(agent_data[i]["agent_profit"]) for i in range(n_agents)]
total_h_profit = sum(agg_data["market_profit"])

labels = [f"Agent {i}" for i in range(n_agents)] + ["Heuristic Avg"]
values = total_rl_profits + [total_h_profit]
colors = [agent_colors[i % len(agent_colors)] for i in range(n_agents)] + ['#e67e22']

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.7)
ax.axhline(y=total_h_profit, color='#e67e22', linestyle='--', alpha=0.6, linewidth=1.2)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + abs(max(values)) * 0.01,
            f"{val:.1f}", ha='center', va='bottom', fontsize=9)
ax.set_title("CTDE: Total Episode Profit — RL Agents vs Heuristic")
ax.set_ylabel("Cumulative Profit")
fig.tight_layout()
plt.show()

print("Done.")

