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
import os
import wandb
_PATHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Paths')

print("Running...")

#All agents train simultaneously from the start
n_agents = 5
total_episodes = 10000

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
        #RL-Minimal: same 2 signals the heuristic rules use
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
                #Floor demand at alpha, cap price at 5x market price
                c_firms[i].De = max(self.params["alpha"], prev_demands[i] * action_pair[0])
                c_firms[i].P = min(max(0.01, prev_prices[i] * action_pair[1]), 5.0 * market_price)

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

    def _compute_profit(self, f):
        dep = self.params["eta"] * float(f.Y_prev) / self.params["k"]
        dep_denom = float(f.K) + dep - float(f.investment)
        dep_value = dep * float(f.capital_value) / dep_denom if abs(dep_denom) > 1e-8 else 0.0
        revenue = float(f.P) * float(f.Q)
        profit = revenue - float(f.wages) - float(f.interests) - dep_value
        return profit * self.params["init_price"] / max(float(self.model.agg.price), 1e-8)

    def step(self, actions, is_warmup=False):
        self._run_model_logic(self.model, actions, burnin=is_warmup)

        #Per-agent profits, sold, unmet
        agent_profits = [self._compute_profit(self.c_firms[i]) for i in range(self.n_agents)]
        agent_sold = [float(self.c_firms[i].Q) for i in range(self.n_agents)]
        agent_unmet = [max(0.0, float(self.c_firms[i].Yd - self.c_firms[i].Q)) for i in range(self.n_agents)]

        #Heuristic benchmark
        h_profits = [self._compute_profit(hf) for hf in self.c_firms[self.n_agents:]]
        avg_h_profit = np.mean(h_profits)

        #Reward: raw profit + competitive bonus (λ=0.5)
        #r_i = profit_i + λ * (profit_i - avg_others)
        all_profits = agent_profits + h_profits
        competitive_lambda = 0.5
        agent_rewards = []
        for i in range(self.n_agents):
            if float(self.c_firms[i].A) <= 0:
                agent_rewards.append(-100.0)
            else:
                others_avg = (sum(all_profits) - agent_profits[i]) / (len(all_profits) - 1)
                reward = agent_profits[i] + competitive_lambda * (agent_profits[i] - others_avg)
                agent_rewards.append(reward)

        return self._get_obs(), agent_rewards, agent_profits, avg_h_profit, agent_sold, agent_unmet


#PPO with GAE, advantage normalization, and gradient clipping (identical to phase 1)
class PPOAgent(nn.Module):
    def __init__(self, state_dim, action_dim, lr=1e-4, gamma=0.99, gae_lambda=0.95):
        super().__init__()
        self.gamma = gamma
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

    def get_action_frozen(self, state):
        #Frozen inference: no gradient, deterministic (mean) action
        with torch.no_grad():
            state = torch.FloatTensor(state)
            mu = self.actor(state)
            return mu

    def update(self, states, actions, old_log_probs, rewards, old_values):
        states = torch.stack(states).detach()
        actions = torch.stack(actions).detach()
        old_log_probs = torch.stack(old_log_probs).detach()
        old_values = torch.stack(old_values).squeeze().detach()

        #GAE (Generalized Advantage Estimation)
        rewards_t = torch.FloatTensor(rewards)
        advantages = torch.zeros_like(rewards_t)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = old_values[t + 1] if t + 1 < len(rewards) else 0.0
            delta = rewards_t[t] + self.gamma * next_value - old_values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae
        returns = (advantages + old_values).detach()

        #Advantage normalization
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

            #Per-dimension entropy weighting (matching phase 1)
            entropy_per_dim = new_dist.entropy()
            entropy_weights = torch.tensor([0.001, 0.01])
            entropy = (entropy_per_dim * entropy_weights).mean()
            actor_loss = -torch.min(surr1, surr2).mean() - entropy
            critic_loss = nn.MSELoss()(self.critic(states).squeeze(), returns)

            self.optimizer.zero_grad()
            (actor_loss + 0.5 * critic_loss).backward()
            nn.utils.clip_grad_norm_(self.parameters(), 0.5)
            self.optimizer.step()


env = SimpleCats(n_agents=n_agents)

#Each agent gets its own PPO network, optimizer, and save file
agents = []
model_paths = []
for i in range(n_agents):
    path = os.path.join(_PATHS, f"IPPO_{i}.pth")
    model_paths.append(path)
    a = PPOAgent(state_dim=2, action_dim=2, lr=1e-4, gamma=0.99, gae_lambda=0.95)
    if os.path.exists(path):
        print(f"Loading existing model for agent {i} from {path}...")
        a.load_state_dict(torch.load(path))
    else:
        print(f"Agent {i}: no existing model found. Starting from scratch.")
    agents.append(a)

wandb.init(
    project="rl-abm",
    name=f"ippo_aao_{n_agents}agent",
    config={
        "obs_type": "minimal_2obs",
        "state_dim": 2, "action_dim": 2, "n_agents": n_agents,
        "total_episodes": total_episodes,
        "episode_length": 500, "warmup_steps": 15,
        "lr": 1e-4, "gamma": 0.99, "gae_lambda": 0.95,
        "ppo_epochs": 10, "clip_range": 0.2, "grad_clip": 0.5,
        "W": 1000, "F": 10, "N": 4,
    },
)

#Per-agent history + aggregate
per_agent_history = [
    {"agent_profit": [], "agent_price": [], "sold": [], "unmet": []}
    for _ in range(n_agents)
]
history = {"avg_rl_profit": [], "market_profit": [], "market_price": [], "rl_price_std": []}


def run_episode():
    obs_all = env.reset()
    buffers = {i: {"states": [], "actions": [], "log_probs": [], "rewards": [], "values": []} for i in range(n_agents)}
    ep_res = [{"p_a": [], "p_ap": [], "s": [], "u": []} for _ in range(n_agents)]
    ep_agg = {"p_m": [], "p_mp": []}

    for t in range(500):
        is_warm = (t < 15)

        action_tensors = [None] * n_agents
        log_ps = [None] * n_agents
        vals = [None] * n_agents

        #All agents sample actions for learning
        for i in range(n_agents):
            action_tensor, log_p, val = agents[i].get_action(obs_all[i])
            action_tensors[i] = action_tensor
            log_ps[i] = log_p
            vals[i] = val

        #Build action list for environment
        if is_warm:
            act = []
        else:
            act = []
            for i in range(n_agents):
                a_np = torch.sigmoid(action_tensors[i]).detach().numpy()
                act.append((a_np[0] * 0.4 + 0.8, a_np[1] * 0.4 + 0.8))

        next_obs_all, rewards, profits, avg_h, solds, unmets = env.step(act, is_warmup=is_warm)

        #Collect training data after warmup
        if not is_warm:
            for i in range(n_agents):
                buffers[i]["states"].append(torch.FloatTensor(obs_all[i]))
                buffers[i]["actions"].append(action_tensors[i])
                buffers[i]["log_probs"].append(log_ps[i])
                buffers[i]["rewards"].append(rewards[i])
                buffers[i]["values"].append(vals[i])

        for i in range(n_agents):
            ep_res[i]["p_a"].append(profits[i])
            ep_res[i]["p_ap"].append(float(env.c_firms[i].P))
            ep_res[i]["s"].append(solds[i])
            ep_res[i]["u"].append(unmets[i])
        ep_agg["p_m"].append(avg_h)
        ep_agg["p_mp"].append(float(env.model.agg.price))

        obs_all = next_obs_all

    #Update all agents
    for i in range(n_agents):
        b = buffers[i]
        agents[i].update(b["states"], b["actions"], b["log_probs"], b["rewards"], b["values"])

    return ep_res, ep_agg


#Main training loop: all agents train simultaneously

try:
    for ep in range(total_episodes):
        ep_res, ep_agg = run_episode()

        #Record per-agent history
        for i in range(n_agents):
            per_agent_history[i]["agent_profit"].append(np.mean(ep_res[i]["p_a"]))
            per_agent_history[i]["agent_price"].append(np.mean(ep_res[i]["p_ap"]))
            per_agent_history[i]["sold"].append(np.mean(ep_res[i]["s"]))
            per_agent_history[i]["unmet"].append(np.mean(ep_res[i]["u"]))

        #Record aggregate history
        active_profits = [per_agent_history[i]["agent_profit"][-1] for i in range(n_agents)]
        agent_prices = [per_agent_history[i]["agent_price"][-1] for i in range(n_agents)]
        history["avg_rl_profit"].append(np.mean(active_profits))
        history["market_profit"].append(np.mean(ep_agg["p_m"]))
        history["market_price"].append(np.mean(ep_agg["p_mp"]))
        history["rl_price_std"].append(np.std(agent_prices))

        #Log metrics to wandb
        log_dict = {
            "episode": ep,
            "avg_rl_profit": history["avg_rl_profit"][-1],
            "market_profit": history["market_profit"][-1],
            "profit_gap": history["avg_rl_profit"][-1] - history["market_profit"][-1],
            "market_price": history["market_price"][-1],
            "rl_price_std": history["rl_price_std"][-1],
        }
        for i in range(n_agents):
            log_dict[f"agent_{i}_profit"] = per_agent_history[i]["agent_profit"][-1]
            log_dict[f"agent_{i}_price"] = per_agent_history[i]["agent_price"][-1]
            log_dict[f"agent_{i}_sold"] = per_agent_history[i]["sold"][-1]
            log_dict[f"agent_{i}_unmet"] = per_agent_history[i]["unmet"][-1]
            log_dict[f"agent_{i}_action_std"] = torch.exp(agents[i].log_std).mean().item()
        wandb.log(log_dict)

        if (ep + 1) % 100 == 0:
            agent_str = " | ".join([f"A{i}: {per_agent_history[i]['agent_profit'][-1]:.0f}" for i in range(n_agents)])
            print(f"Ep {ep + 1} | {agent_str} | H: {history['market_profit'][-1]:.0f}")

except KeyboardInterrupt:
    print(f"\n--- Interrupted after {len(history['avg_rl_profit'])} episodes. Saving and plotting... ---")

#Save each agent's model
for i in range(n_agents):
    torch.save(agents[i].state_dict(), model_paths[i])
    print(f"Agent {i} saved to {model_paths[i]}")
wandb.finish()