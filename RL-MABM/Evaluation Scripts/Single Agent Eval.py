import numpy as np
import math
import juliacall
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from juliacall import Main as jl
import matplotlib.pyplot as plt
import os
_PATHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Paths')
print("Running combined PPO + Q-Learning evaluation...")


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
            for i, action_pair in enumerate(actions):
                c_firms[i].De = max(self.params["alpha"], prev_demands[i] * action_pair[0])
                c_firms[i].P = max(0.01, prev_prices[i] * action_pair[1])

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

    def step(self, actions, is_warmup=False):
        self._run_model_logic(self.model, actions, burnin=is_warmup)
        f = self.c_firms[0]
        sold = float(f.Q)
        unmet = max(0.0, float(f.Yd - f.Q))
        dep = self.params["eta"] * float(f.Y_prev) / self.params["k"]
        dep_denom = float(f.K) + dep - float(f.investment)
        dep_value = dep * float(f.capital_value) / dep_denom if abs(dep_denom) > 1e-8 else 0.0
        revenue = float(f.P) * float(f.Q)
        agent_profit = revenue - float(f.wages) - float(f.interests) - dep_value
        agent_profit = agent_profit * self.params["init_price"] / max(float(self.model.agg.price), 1e-8)

        h_profits = []
        for hf in self.c_firms[self.n_agents:]:
            h_dep = self.params["eta"] * float(hf.Y_prev) / self.params["k"]
            h_dep_denom = float(hf.K) + h_dep - float(hf.investment)
            h_dep_val = h_dep * float(hf.capital_value) / h_dep_denom if abs(h_dep_denom) > 1e-8 else 0.0
            h_rev = float(hf.P) * float(hf.Q)
            h_prof = h_rev - float(hf.wages) - float(hf.interests) - h_dep_val
            h_prof = h_prof * self.params["init_price"] / max(float(self.model.agg.price), 1e-8)
            h_profits.append(h_prof)
        avg_h_profit = np.mean(h_profits)

        return self._get_obs(), agent_profit, avg_h_profit, sold, unmet


#PPO agent (2-action, continuous)
class PPOAgent(nn.Module):
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, gae_lambda=0.95):
        super().__init__()
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.actor = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                   nn.Linear(64, action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

    def get_action_greedy(self, state):
        state = torch.FloatTensor(state)
        mu = self.actor(state)
        return torch.sigmoid(mu).detach().numpy()


#Q-Learning agent (tabular, discrete)
class TabularQAgent:
    def __init__(self, n_stock_bins=6, n_price_bins=6, n_prod_levels=7, n_price_levels=7):
        self.stock_bins = [-1.0, -0.3, 0.0, 0.3, 1.0]
        self.price_bins = [-1.0, -0.3, 0.0, 0.3, 1.0]
        self.n_stock_bins = n_stock_bins
        self.n_price_bins = n_price_bins
        self.prod_levels = np.linspace(0.8, 1.2, n_prod_levels)
        self.price_levels = np.linspace(0.8, 1.2, n_price_levels)
        self.n_actions = n_prod_levels * n_price_levels
        self.n_states = n_stock_bins * n_price_bins
        self.Q = np.zeros((self.n_states, self.n_actions))

    def discretize_state(self, obs):
        stock_bin = np.digitize(obs[0], self.stock_bins)
        price_bin = np.digitize(obs[1], self.price_bins)
        return stock_bin * self.n_price_bins + price_bin

    def action_to_multipliers(self, action_idx):
        prod_idx = action_idx // len(self.price_levels)
        price_idx = action_idx % len(self.price_levels)
        return self.prod_levels[prod_idx], self.price_levels[price_idx]

    def get_action(self, obs):
        state = self.discretize_state(obs)
        return np.argmax(self.Q[state])


def make_empty_data():
    return {
        "agent_profit": [], "market_profit": [], "agent_price": [], "market_price": [],
        "sold": [], "unmet": [], "De": [], "workers": [], "capital": [], "K_dem": [],
        "prod_mult": [], "price_mult": [],
        "avg_h_price": [], "min_h_price": [], "avg_h_sold": [], "margin": [], "avg_h_markup": [],
    }


def collect_heuristic_data(env, f, data):
    #Heuristic comparison data
    h_prices = [float(hf.P) for hf in env.c_firms[env.n_agents:]]
    data["avg_h_price"].append(np.mean(h_prices))
    data["min_h_price"].append(min(h_prices))
    data["avg_h_sold"].append(np.mean([float(hf.Q) for hf in env.c_firms[env.n_agents:]]))

    #Markup = price - unit cost
    dep = env.params["eta"] * float(f.Y_prev) / env.params["k"]
    dep_denom = float(f.K) + dep - float(f.investment)
    dep_value = dep * float(f.capital_value) / dep_denom if abs(dep_denom) > 1e-8 else 0.0
    total_cost = float(f.wages) + float(f.interests) + dep_value
    y_prev = float(f.Y_prev)
    unit_cost = total_cost / y_prev if y_prev > 0 else float('nan')
    data["margin"].append(float(f.P) - unit_cost)

    h_markups = []
    for hf in env.c_firms[env.n_agents:]:
        h_dep = env.params["eta"] * float(hf.Y_prev) / env.params["k"]
        h_dep_denom = float(hf.K) + h_dep - float(hf.investment)
        h_dep_val = h_dep * float(hf.capital_value) / h_dep_denom if abs(h_dep_denom) > 1e-8 else 0.0
        h_y_prev = float(hf.Y_prev)
        if h_y_prev > 0:
            h_unit_cost = (float(hf.wages) + float(hf.interests) + h_dep_val) / h_y_prev
            h_markups.append(float(hf.P) - h_unit_cost)
    data["avg_h_markup"].append(np.mean(h_markups) if h_markups else float('nan'))


#Load PPO agent
ppo_path = os.path.join(_PATHS, "SingleAgentPPO.pth")
ppo_env = SimpleCats(n_agents=1)
ppo_agent = PPOAgent(state_dim=2, action_dim=2)
ppo_agent.load_state_dict(torch.load(ppo_path))
ppo_agent.eval()
print(f"Loaded PPO from {ppo_path}")

#Load Q-Learning agent
ql_path = os.path.join(_PATHS, "SingleAgentQL.npy")
ql_env = SimpleCats(n_agents=1)
ql_agent = TabularQAgent()
ql_agent.Q = np.load(ql_path)
print(f"Loaded Q-table from {ql_path}")

#Run PPO episode
ppo_data = make_empty_data()
obs = ppo_env.reset()[0]
for t in range(500):
    is_warm = (t < 15)
    a_np = ppo_agent.get_action_greedy(obs)
    prod_mult = a_np[0] * 0.4 + 0.8
    price_mult = a_np[1] * 0.4 + 0.8
    act = [] if is_warm else [(prod_mult, price_mult)]
    next_obs_list, p_a, p_m, s, u = ppo_env.step(act, is_warmup=is_warm)
    f = ppo_env.c_firms[0]
    ppo_data["agent_profit"].append(p_a)
    ppo_data["market_profit"].append(p_m)
    ppo_data["agent_price"].append(float(f.P))
    ppo_data["market_price"].append(float(ppo_env.model.agg.price))
    ppo_data["sold"].append(s)
    ppo_data["unmet"].append(u)
    ppo_data["De"].append(float(f.De))
    ppo_data["workers"].append(float(f.Leff))
    ppo_data["capital"].append(float(f.K))
    ppo_data["K_dem"].append(float(f.K_dem))
    ppo_data["prod_mult"].append(prod_mult if not is_warm else 1.0)
    ppo_data["price_mult"].append(price_mult if not is_warm else 1.0)
    collect_heuristic_data(ppo_env, f, ppo_data)
    obs = next_obs_list[0]
print("PPO episode complete.")

#Run Q-Learning episode
ql_data = make_empty_data()
obs = ql_env.reset()[0]
for t in range(500):
    is_warm = (t < 15)
    action_idx = ql_agent.get_action(obs)
    prod_mult, price_mult = ql_agent.action_to_multipliers(action_idx)
    act = [] if is_warm else [(prod_mult, price_mult)]
    next_obs_list, p_a, p_m, s, u = ql_env.step(act, is_warmup=is_warm)
    f = ql_env.c_firms[0]
    ql_data["agent_profit"].append(p_a)
    ql_data["market_profit"].append(p_m)
    ql_data["agent_price"].append(float(f.P))
    ql_data["market_price"].append(float(ql_env.model.agg.price))
    ql_data["sold"].append(s)
    ql_data["unmet"].append(u)
    ql_data["De"].append(float(f.De))
    ql_data["workers"].append(float(f.Leff))
    ql_data["capital"].append(float(f.K))
    ql_data["K_dem"].append(float(f.K_dem))
    ql_data["prod_mult"].append(prod_mult if not is_warm else 1.0)
    ql_data["price_mult"].append(price_mult if not is_warm else 1.0)
    collect_heuristic_data(ql_env, f, ql_data)
    obs = next_obs_list[0]
print("Q-Learning episode complete. Plotting...")

#Plotting - handled by Claude
x = range(500)

def ma(series, window=20):
    return np.convolve(series, np.ones(window)/window, mode='valid')

def ma_x(series, window=20):
    return range(window - 1, len(series))

def ma_nan(arr):
    return [np.nanmean(arr[max(0, t-19):t+1]) for t in range(len(arr))]

def save_side_by_side(filename, plot_fn_left, plot_fn_right, title_left, title_right):
    fig, (ax_l, ax_r) = plt.subplots(2, 1, figsize=(6, 8))
    plot_fn_left(ax_l)
    plot_fn_right(ax_r)
    ax_l.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
    ax_r.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
    ax_l.set_title(title_left)
    ax_r.set_title(title_right)
    ax_l.set_xlabel("Step")
    ax_r.set_xlabel("Step")
    ax_l.legend()
    ax_r.legend()
    fig.tight_layout()
    plt.show()


save_side_by_side("price.png",
    lambda ax: (
        ax.plot(x, ppo_data["agent_price"], color='#9b59b6', label='Agent Price'),
        ax.plot(x, ppo_data["market_price"], color='#2c3e50', label='Market Avg Price', linestyle='--'),
        ax.plot(x, ppo_data["avg_h_price"], color='#e67e22', label='Heuristic Avg Price', linestyle=':'),
        ax.plot(x, ppo_data["min_h_price"], color='#e74c3c', label='Heuristic Min Price', linestyle='--', linewidth=1.5),
        ax.set_ylabel("Price"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["agent_price"], color='#9b59b6', label='Agent Price'),
        ax.plot(x, ql_data["market_price"], color='#2c3e50', label='Market Avg Price', linestyle='--'),
        ax.plot(x, ql_data["avg_h_price"], color='#e67e22', label='Heuristic Avg Price', linestyle=':'),
        ax.plot(x, ql_data["min_h_price"], color='#e74c3c', label='Heuristic Min Price', linestyle='--', linewidth=1.5),
        ax.set_ylabel("Price"),
    ),
    "PPO: Price", "Q-Learning: Price",
)

save_side_by_side("profit.png",
    lambda ax: (
        ax.plot(x, ppo_data["agent_profit"], color='#3498db', alpha=0.25),
        ax.plot(x, ppo_data["market_profit"], color='#e67e22', alpha=0.25, linestyle='--'),
        ax.plot(list(ma_x(ppo_data["agent_profit"])), ma(ppo_data["agent_profit"]), color='#3498db', label='Agent Profit (MA20)'),
        ax.plot(list(ma_x(ppo_data["market_profit"])), ma(ppo_data["market_profit"]), color='#e67e22', label='Heuristic Avg (MA20)', linestyle='--'),
        ax.set_ylabel("Profit"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["agent_profit"], color='#3498db', alpha=0.25),
        ax.plot(x, ql_data["market_profit"], color='#e67e22', alpha=0.25, linestyle='--'),
        ax.plot(list(ma_x(ql_data["agent_profit"])), ma(ql_data["agent_profit"]), color='#3498db', label='Agent Profit (MA20)'),
        ax.plot(list(ma_x(ql_data["market_profit"])), ma(ql_data["market_profit"]), color='#e67e22', label='Heuristic Avg (MA20)', linestyle='--'),
        ax.set_ylabel("Profit"),
    ),
    "PPO: Profit", "Q-Learning: Profit",
)

save_side_by_side("sold.png",
    lambda ax: (
        ax.plot(x, ppo_data["sold"], color='#2ecc71', label='Agent Sold'),
        ax.plot(x, ppo_data["avg_h_sold"], color='#e67e22', label='Heuristic Avg Sold', linestyle='--'),
        ax.set_ylabel("Quantity"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["sold"], color='#2ecc71', label='Agent Sold'),
        ax.plot(x, ql_data["avg_h_sold"], color='#e67e22', label='Heuristic Avg Sold', linestyle='--'),
        ax.set_ylabel("Quantity"),
    ),
    "PPO: Quantity Sold", "Q-Learning: Quantity Sold",
)

save_side_by_side("unmet_demand.png",
    lambda ax: (
        ax.plot(x, ppo_data["unmet"], color='#e74c3c', alpha=0.25),
        ax.plot(list(ma_x(ppo_data["unmet"])), ma(ppo_data["unmet"]), color='#e74c3c', label='Unmet Demand (MA20)'),
        ax.set_ylabel("Quantity"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["unmet"], color='#e74c3c', alpha=0.25),
        ax.plot(list(ma_x(ql_data["unmet"])), ma(ql_data["unmet"]), color='#e74c3c', label='Unmet Demand (MA20)'),
        ax.set_ylabel("Quantity"),
    ),
    "PPO: Unmet Demand", "Q-Learning: Unmet Demand",
)

alpha = ppo_env.params["alpha"]
ppo_desired = [d / alpha for d in ppo_data["De"]]
ppo_wtop = max(ppo_data["workers"]) * 1.15
ppo_desired_cap = [min(d, ppo_wtop) for d in ppo_desired]

ql_desired = [d / alpha for d in ql_data["De"]]
ql_wtop = max(ql_data["workers"]) * 1.15
ql_desired_cap = [min(d, ql_wtop) for d in ql_desired]

save_side_by_side("workers.png",
    lambda ax: (
        ax.plot(x, ppo_data["workers"], color='#1abc9c', label='Workers (Leff)'),
        ax.plot(x, ppo_desired_cap, color='#e67e22', label='Desired Workers (De/α)', alpha=0.7, linestyle='--'),
        ax.set_ylim(bottom=0, top=ppo_wtop),
        ax.set_ylabel("Workers"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["workers"], color='#1abc9c', label='Workers (Leff)'),
        ax.plot(x, ql_desired_cap, color='#e67e22', label='Desired Workers (De/α)', alpha=0.7, linestyle='--'),
        ax.set_ylim(bottom=0, top=ql_wtop),
        ax.set_ylabel("Workers"),
    ),
    "PPO: Workers", "Q-Learning: Workers",
)

save_side_by_side("capital.png",
    lambda ax: (
        ax.plot(x, ppo_data["capital"], color='#3498db', label='Capital Stock (K)'),
        ax.plot(x, ppo_data["K_dem"], color='#e74c3c', label='Capital Demand (K_dem)', linestyle='--'),
        ax.set_ylabel("Capital"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["capital"], color='#3498db', label='Capital Stock (K)'),
        ax.plot(x, ql_data["K_dem"], color='#e74c3c', label='Capital Demand (K_dem)', linestyle='--'),
        ax.set_ylabel("Capital"),
    ),
    "PPO: Capital", "Q-Learning: Capital",
)

save_side_by_side("prod_action.png",
    lambda ax: (
        ax.plot(x, ppo_data["prod_mult"], color='#e67e22', alpha=0.5),
        ax.plot(list(ma_x(ppo_data["prod_mult"])), ma(ppo_data["prod_mult"]), color='#e67e22', label='Production Mult (MA20)'),
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5),
        ax.set_ylabel("Multiplier"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["prod_mult"], color='#e67e22', alpha=0.5),
        ax.plot(list(ma_x(ql_data["prod_mult"])), ma(ql_data["prod_mult"]), color='#e67e22', label='Production Mult (MA20)'),
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5),
        ax.set_ylabel("Multiplier"),
    ),
    "PPO: Production Action", "Q-Learning: Production Action",
)

save_side_by_side("price_action.png",
    lambda ax: (
        ax.plot(x, ppo_data["price_mult"], color='#9b59b6', alpha=0.55),
        ax.plot(list(ma_x(ppo_data["price_mult"])), ma(ppo_data["price_mult"]), color='#9b59b6', label='Price Mult (MA20)'),
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5),
        ax.set_ylabel("Multiplier"),
    ),
    lambda ax: (
        ax.plot(x, ql_data["price_mult"], color='#9b59b6', alpha=0.55),
        ax.plot(list(ma_x(ql_data["price_mult"])), ma(ql_data["price_mult"]), color='#9b59b6', label='Price Mult (MA20)'),
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5),
        ax.set_ylabel("Multiplier"),
    ),
    "PPO: Price Action", "Q-Learning: Price Action",
)

ppo_m = np.array(ppo_data["margin"], dtype=float)
ppo_hm = np.array(ppo_data["avg_h_markup"], dtype=float)
ppo_ma_agent = ma_nan(ppo_m)
ppo_ma_heur = ma_nan(ppo_hm)

ql_m = np.array(ql_data["margin"], dtype=float)
ql_hm = np.array(ql_data["avg_h_markup"], dtype=float)
ql_ma_agent = ma_nan(ql_m)
ql_ma_heur = ma_nan(ql_hm)

all_markup_vals = list(ppo_ma_agent) + list(ppo_ma_heur) + list(ql_ma_agent) + list(ql_ma_heur)
_markup_max = np.nanmax(all_markup_vals) if len(all_markup_vals) > 0 else None
markup_ylim = 1.2 * _markup_max if _markup_max and _markup_max > 0 else None

fig, (ax_l, ax_r) = plt.subplots(2, 1, figsize=(6, 8))
ax_l.plot(x, ppo_m, color='#3498db', alpha=0.12)
ax_l.plot(x, ppo_ma_agent, color='#3498db', label='Agent Markup (MA20)')
ax_l.plot(x, ppo_hm, color='#e67e22', alpha=0.2)
ax_l.plot(x, ppo_ma_heur, color='#e67e22', linestyle='--', label='Heuristic Avg (MA20)', linewidth=2)
ax_l.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax_l.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
if markup_ylim:
    ax_l.set_ylim(top=markup_ylim)
ax_l.set_title("PPO: Markup (Price - Unit Cost)")
ax_l.set_xlabel("Step")
ax_l.set_ylabel("Markup")
ax_l.legend()

ax_r.plot(x, ql_m, color='#3498db', alpha=0.12)
ax_r.plot(x, ql_ma_agent, color='#3498db', label='Agent Markup (MA20)')
ax_r.plot(x, ql_hm, color='#e67e22', alpha=0.2)
ax_r.plot(x, ql_ma_heur, color='#e67e22', linestyle='--', label='Heuristic Avg (MA20)', linewidth=2)
ax_r.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax_r.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Warmup end')
if markup_ylim:
    ax_r.set_ylim(top=markup_ylim)
ax_r.set_title("Q-Learning: Markup (Price - Unit Cost)")
ax_r.set_xlabel("Step")
ax_r.set_ylabel("Markup")
ax_r.legend()

fig.tight_layout()
plt.show()

