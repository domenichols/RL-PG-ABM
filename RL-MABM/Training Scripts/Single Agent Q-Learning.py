import numpy as np
import math
import juliacall
import gymnasium as gym
from juliacall import Main as jl
import matplotlib.pyplot as plt

print("Running...")
class SimpleCats(gym.Env):
    def __init__(self, n_agents=1):
        #Standard Assenza et al. (2015) parameters, F=10 for concentrated market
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
        #Obs: log(Y_prev/Yd) = inventory gap, log(P/agg.price) = price gap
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
        #Gets firm 0's De and P
        prev_demands = [float(f.De) for f in c_firms[:self.n_agents]]
        prev_prices = [float(f.P) for f in c_firms[:self.n_agents]]
        jl.ABCredit.reset_gov_and_banking_variables_b(target_model)
        jl.ABCredit.set_bond_interest_rate_b(target_model.gov, target_model)

        if burnin or not actions:
            jl.ABCredit.firms_decide_price_quantity_b(c_firms, target_model)
        else:
            jl.ABCredit.firms_decide_price_quantity_b(c_firms, target_model) #Lets heuristic run on all firms, setting their De and P
            #Overwrites firm 0's De and P with the agent's chosen values in the previous period (lets agent multiply from last value instead of new value)
            for i, action_pair in enumerate(actions):
                c_firms[i].De = max(self.params["alpha"], prev_demands[i] * action_pair[0])
                c_firms[i].P = max(0.01, prev_prices[i] * action_pair[1])

        #Rest of the ABM cycle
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
        jl.ABCredit.consumption_goods_market_b(jl.cat(target_model.workers, c_firms, k_firms, dims=1), c_firms,
                                               target_model)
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

        #Real profits: revenue - wages - interest - depreciation (deflated)
        dep = self.params["eta"] * float(f.Y_prev) / self.params["k"]
        dep_denom = float(f.K) + dep - float(f.investment)
        dep_value = dep * float(f.capital_value) / dep_denom if abs(dep_denom) > 1e-8 else 0.0
        revenue = float(f.P) * float(f.Q)
        agent_profit = revenue - float(f.wages) - float(f.interests) - dep_value
        agent_profit = agent_profit * self.params["init_price"] / max(float(self.model.agg.price), 1e-8)

        #Heuristic benchmark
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

        #Reward: real profit; -100 for bankruptcy
        if float(f.A) <= 0:
            reward = -100.0
        else:
            reward = agent_profit

        return self._get_obs(), reward, agent_profit, avg_h_profit, sold, unmet


#Q-LEARNING AGENT
class TabularQAgent:
    def __init__(self, n_stock_bins=6, n_price_bins=6, n_prod_levels=7, n_price_levels=7,
                 lr=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05, total_episodes=10000):
        #Binning inputs
        self.stock_bins = [-1.0, -0.3, 0.0, 0.3, 1.0]
        self.price_bins = [-1.0, -0.3, 0.0, 0.3, 1.0]
        self.n_stock_bins = n_stock_bins
        self.n_price_bins = n_price_bins

        #Binning actions
        self.prod_levels = np.linspace(0.8, 1.2, n_prod_levels)
        self.price_levels = np.linspace(0.8, 1.2, n_price_levels)
        self.n_actions = n_prod_levels * n_price_levels

        #Creating Q-Table
        self.n_states = n_stock_bins * n_price_bins
        self.Q = np.zeros((self.n_states, self.n_actions))

        #Hyperparameters
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.total_episodes = total_episodes

        #Epsilon decay rate set to reach epsilon_end at the end of the simulation
        self.decay_rate = -math.log(epsilon_end / epsilon_start) / total_episodes
        self.episode = 0

    #Map inputs to bins
    def discretize_state(self, obs):
        stock_bin = np.digitize(obs[0], self.stock_bins)
        price_bin = np.digitize(obs[1], self.price_bins)
        return stock_bin * self.n_price_bins + price_bin

    #Map actions to multiplication pair
    def action_to_multipliers(self, action_idx):
        prod_idx = action_idx // len(self.price_levels)
        price_idx = action_idx % len(self.price_levels)
        return self.prod_levels[prod_idx], self.price_levels[price_idx]

    #Epsilon-greedy action selection
    def get_action(self, obs):
        state = self.discretize_state(obs)
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_actions)
        else:
            action = np.argmax(self.Q[state])
        return action, state

    #Q-Learning update Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))=
    def update(self, state, action, reward, next_obs):
        next_state = self.discretize_state(next_obs)
        best_next = np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.lr * td_error

    #Decay epsilon
    def decay_epsilon(self):
        self.episode += 1
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * math.exp(-self.decay_rate * self.episode)


import os
import wandb
_PATHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Paths')

#SIMULATION
model_path = os.path.join(_PATHS, "SingleAgentQL.npy")
n_repeats, ep_per_block = 50, 100

env = SimpleCats(n_agents=1)
agent = TabularQAgent(n_stock_bins=6, n_price_bins=6, n_prod_levels=7, n_price_levels=7,
                      lr=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05, total_episodes=(n_repeats - 1) * ep_per_block)

if os.path.exists(model_path):
    print(f"Loading existing Q-table from {model_path}...")
    agent.Q = np.load(model_path)
else:
    print("No existing Q-table found. Starting from scratch.")

wandb.init(
    project="rl-abm",
    name="qlearning_minimal_2obs_v1",
    config={
        "algorithm": "tabular_q_learning",
        "obs_type": "minimal_2obs",
        "n_stock_bins": 6,
        "n_price_bins": 6,
        "n_prod_levels": 7,
        "n_price_levels": 7,
        "n_states": 36,
        "n_actions": 49,
        "q_table_size": 1764,
        "n_agents": 1,
        "n_repeats": n_repeats,
        "ep_per_block": ep_per_block,
        "episode_length": 500,
        "warmup_steps": 15,
        "lr": 0.1,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay": 0.9995,
        "W": 1000, "F": 10, "N": 4,
    },
)

history = {"agent_profit": [], "market_profit": [], "sold": [], "unmet": [], "agent_price": [], "market_price": []}

try:
    for r in range(n_repeats):
        print(f"\n--- Training Block {r + 1} ---")
        #Final 100 steps set epsilon=0
        is_final_block = (r == n_repeats - 1)
        if is_final_block:
            agent.epsilon = 0.0
        for e in range(ep_per_block):
            obs = env.reset()[0]
            ep_res = {"p_a": [], "p_m": [], "s": [], "u": [], "p_ap": [], "p_mp": []}
            ep_reward_sum = 0.0

            for t in range(500):
                is_warm = (t < 15)
                action_idx, state_idx = agent.get_action(obs)
                prod_mult, price_mult = agent.action_to_multipliers(action_idx)

                act = [] if is_warm else [(prod_mult, price_mult)]
                next_obs_list, reward, p_a, p_m, s, u = env.step(act, is_warmup=is_warm)
                next_obs = next_obs_list[0]

                #Update Q-table
                if not is_warm:
                    agent.update(state_idx, action_idx, reward, next_obs)

                ep_reward_sum += reward
                ep_res["p_a"].append(p_a)
                ep_res["p_m"].append(p_m)
                ep_res["s"].append(s)
                ep_res["u"].append(u)
                ep_res["p_ap"].append(float(env.c_firms[0].P))
                ep_res["p_mp"].append(float(env.model.agg.price))

                obs = next_obs

            #Decay epsilon
            if not is_final_block:
                agent.decay_epsilon()

            history["agent_profit"].append(np.mean(ep_res["p_a"]))
            history["market_profit"].append(np.mean(ep_res["p_m"]))
            history["sold"].append(np.mean(ep_res["s"]))
            history["unmet"].append(np.mean(ep_res["u"]))
            history["agent_price"].append(np.mean(ep_res["p_ap"]))
            history["market_price"].append(np.mean(ep_res["p_mp"]))

            #Log metrics to wandb
            global_ep = r * ep_per_block + e
            q_nonzero = np.count_nonzero(agent.Q)
            wandb.log({
                "episode": global_ep,
                "agent_profit": history["agent_profit"][-1],
                "market_profit": history["market_profit"][-1],
                "profit_gap": history["agent_profit"][-1] - history["market_profit"][-1],
                "agent_price": history["agent_price"][-1],
                "market_price": history["market_price"][-1],
                "sold": history["sold"][-1],
                "unmet_demand": history["unmet"][-1],
                "ep_reward_sum": ep_reward_sum,
                "epsilon": agent.epsilon,
                "q_table_coverage": q_nonzero / agent.Q.size,
                "q_value_mean": np.mean(agent.Q[agent.Q != 0]) if q_nonzero > 0 else 0.0,
            })

            if (e + 1) % 100 == 0: print(f"Ep {e + 1} | Profit: {history['agent_profit'][-1]:.0f} | Eps: {agent.epsilon:.3f}")

except KeyboardInterrupt:
    print(f"\n--- Interrupted after {len(history['agent_profit'])} episodes. Saving and plotting... ---")

np.save(model_path, agent.Q)
np.save("history_qlearning.npy", history)
wandb.finish()