import numpy as np
import math
import juliacall
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions as dist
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
        prev_demands = [float(f.De) for f in c_firms[:self.n_agents]]
        prev_prices = [float(f.P) for f in c_firms[:self.n_agents]]
        jl.ABCredit.reset_gov_and_banking_variables_b(target_model)
        jl.ABCredit.set_bond_interest_rate_b(target_model.gov, target_model)

        if burnin or not actions:
            jl.ABCredit.firms_decide_price_quantity_b(c_firms, target_model)
        else:
            jl.ABCredit.firms_decide_price_quantity_b(c_firms, target_model)
            for i, action_pair in enumerate(actions):
                #Floor demand at alpha, no artificial price floor
                c_firms[i].De = max(self.params["alpha"], prev_demands[i] * action_pair[0])
                c_firms[i].P = max(0.01, prev_prices[i] * action_pair[1])

        # Complete cycle calls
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


#PPO with GAE, advantage normalization, and gradient clipping
class PPOAgent(nn.Module):
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, gae_lambda=0.95):
        super().__init__()
        self.gamma = gamma
        #lambda=0.95: standard bias-variance balance (Schulman et al.)
        self.gae_lambda = gae_lambda

        self.actor = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                   nn.Linear(64, action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

    def get_action(self, state):
        state = torch.FloatTensor(state)
        mu = self.actor(state)
        std = torch.exp(self.log_std)
        dist_obj = dist.Normal(mu, std)
        action = dist_obj.sample()
        return action, dist_obj.log_prob(action).detach(), self.critic(state).detach()

    def update(self, states, actions, old_log_probs, rewards, old_values):
        states = torch.stack(states).detach()
        actions = torch.stack(actions).detach()
        old_log_probs = torch.stack(old_log_probs).detach()
        old_values = torch.stack(old_values).squeeze().detach()

        #GAE: smoothed advantage using TD residuals
        rewards_t = torch.FloatTensor(rewards)
        advantages = torch.zeros_like(rewards_t)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = old_values[t + 1] if t + 1 < len(rewards) else 0.0
            delta = rewards_t[t] + self.gamma * next_value - old_values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae
        returns = (advantages + old_values).detach()

        #Advantage normalization: stabilises gradient scale
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = advantages.detach()

        #PPO optimization loop: 10 epochs per batch
        for _ in range(10):
            mu = self.actor(states)
            std = torch.exp(self.log_std)
            new_dist = dist.Normal(mu, std)
            new_log_probs = new_dist.log_prob(actions)

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages.unsqueeze(-1)
            surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages.unsqueeze(-1)

            #Per-dim entropy weighting (production lower due to noise, price higher for exploration)
            entropy_per_dim = new_dist.entropy()
            entropy_weights = torch.tensor([0.001, 0.01])
            entropy = (entropy_per_dim * entropy_weights).mean()
            actor_loss = -torch.min(surr1, surr2).mean() - entropy
            critic_loss = nn.MSELoss()(self.critic(states).squeeze(), returns)

            self.optimizer.zero_grad()
            (actor_loss + 0.5 * critic_loss).backward()
            #Gradient clipping at 0.5
            nn.utils.clip_grad_norm_(self.parameters(), 0.5)
            self.optimizer.step()


import os
import wandb
_PATHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Paths')

model_path = os.path.join(_PATHS, "SingleAgentPPO.pth")

env = SimpleCats(n_agents=1)
agent = PPOAgent(state_dim=2, action_dim=2, lr=3e-4, gamma=0.99, gae_lambda=0.95)

if os.path.exists(model_path):
    print(f"Loading existing model from {model_path}...")
    agent.load_state_dict(torch.load(model_path))
else:
    print("No existing model found. Starting from scratch.")

n_repeats, ep_per_block = 100, 100

wandb.init(
    project="rl-abm",
    name="ppo_2action_zc2",
    config={
        "obs_type": "minimal_2obs",
        "state_dim": 2,
        "action_dim": 2,
        "n_agents": 1,
        "n_repeats": n_repeats,
        "ep_per_block": ep_per_block,
        "episode_length": 500,
        "warmup_steps": 15,
        "lr": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "ppo_epochs": 10,
        "clip_range": 0.2,
        "grad_clip": 0.5,
        "W": 1000, "F": 10, "N": 4,
    },
)

history = {"agent_profit": [], "market_profit": [], "sold": [], "unmet": [], "agent_price": [], "market_price": []}

try:
    for r in range(n_repeats):
        print(f"\n--- Training Block {r + 1} ---")
        for e in range(ep_per_block):
            obs = env.reset()[0]
            states, actions, log_probs, rewards, values = [], [], [], [], []
            ep_res = {"p_a": [], "p_m": [], "s": [], "u": [], "p_ap": [], "p_mp": []}

            for t in range(500):
                is_warm = (t < 15)
                action_tensor, log_p, val = agent.get_action(obs)
                a_np = torch.sigmoid(action_tensor).detach().numpy()

                act = [] if is_warm else [(a_np[0] * 0.4 + 0.8, a_np[1] * 0.4 + 0.8)]
                next_obs_list, reward, p_a, p_m, s, u = env.step(act, is_warmup=is_warm)

                #Skip warmup steps from training buffer
                if not is_warm:
                    states.append(torch.FloatTensor(obs))
                    actions.append(action_tensor)
                    log_probs.append(log_p)
                    rewards.append(reward)
                    values.append(val)

                ep_res["p_a"].append(p_a)
                ep_res["p_m"].append(p_m)
                ep_res["s"].append(s)
                ep_res["u"].append(u)
                ep_res["p_ap"].append(float(env.c_firms[0].P))
                ep_res["p_mp"].append(float(env.model.agg.price))

                obs = next_obs_list[0]

            agent.update(states, actions, log_probs, rewards, values)
            history["agent_profit"].append(np.mean(ep_res["p_a"]))
            history["market_profit"].append(np.mean(ep_res["p_m"]))
            history["sold"].append(np.mean(ep_res["s"]))
            history["unmet"].append(np.mean(ep_res["u"]))
            history["agent_price"].append(np.mean(ep_res["p_ap"]))
            history["market_price"].append(np.mean(ep_res["p_mp"]))

            global_ep = r * ep_per_block + e
            wandb.log({
                "episode": global_ep,
                "agent_profit": history["agent_profit"][-1],
                "market_profit": history["market_profit"][-1],
                "profit_gap": history["agent_profit"][-1] - history["market_profit"][-1],
                "agent_price": history["agent_price"][-1],
                "market_price": history["market_price"][-1],
                "sold": history["sold"][-1],
                "unmet_demand": history["unmet"][-1],
                "ep_reward_sum": sum(rewards),
                "action_std": torch.exp(agent.log_std).mean().item(),
                "action_std_prod": torch.exp(agent.log_std[0]).item(),
                "action_std_price": torch.exp(agent.log_std[1]).item(),
            })

            if (e + 1) % 100 == 0: print(f"Ep {e + 1} | Profit: {history['agent_profit'][-1]:.0f}")

except KeyboardInterrupt:
    print(f"\n--- Interrupted after {len(history['agent_profit'])} episodes. Saving and plotting... ---")

torch.save(agent.state_dict(), model_path)
wandb.finish()