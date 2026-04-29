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

#All agents train simultaneously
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

        agent_profits = [self._compute_profit(self.c_firms[i]) for i in range(self.n_agents)]
        agent_sold = [float(self.c_firms[i].Q) for i in range(self.n_agents)]
        agent_unmet = [max(0.0, float(self.c_firms[i].Yd - self.c_firms[i].Q)) for i in range(self.n_agents)]

        #Heuristic benchmark
        h_profits = [self._compute_profit(hf) for hf in self.c_firms[self.n_agents:]]
        avg_h_profit = np.mean(h_profits)

        #Reward: profit + competitive bonus; -100 for bankruptcy
        avg_agent_profit = np.mean(agent_profits)
        agent_rewards = []
        for i in range(self.n_agents):
            if float(self.c_firms[i].A) <= 0:
                agent_rewards.append(-100.0)
            else:
                competitive_bonus = 0.5 * (agent_profits[i] - avg_agent_profit)
                agent_rewards.append(agent_profits[i] + competitive_bonus)

        return self._get_obs(), agent_rewards, agent_profits, avg_h_profit, agent_sold, agent_unmet


#Actor: local obs (2-dim) → actions, one per agent
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                 nn.Linear(64, action_dim))
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        mu = self.net(state)
        std = torch.exp(self.log_std)
        return mu, std

    def get_action(self, state):
        state = torch.FloatTensor(state)
        mu, std = self.forward(state)
        dist_obj = dist.Normal(mu, std)
        action = dist_obj.sample()
        return action, dist_obj.log_prob(action).detach()


#Central critic: global obs (10-dim) → V(s), shared by all agents
class CentralCritic(nn.Module):
    def __init__(self, global_state_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(global_state_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                                 nn.Linear(128, 1))

    def forward(self, global_state):
        return self.net(global_state)


env = SimpleCats(n_agents=n_agents)

state_dim = 2
action_dim = 2
global_state_dim = n_agents * state_dim
gamma = 0.99
gae_lambda = 0.95
actor_lr = 3e-4
critic_lr = 3e-4

#Each agent has its own actor and optimizer
actors = []
actor_optimizers = []
actor_paths = []
for i in range(n_agents):
    path = os.path.join(_PATHS, f"CTDEPPO_{i}.pth")
    actor_paths.append(path)
    actor = Actor(state_dim, action_dim)
    if os.path.exists(path):
        print(f"Loading existing actor for agent {i} from {path}...")
        actor.load_state_dict(torch.load(path))
    else:
        print(f"Agent {i}: no existing actor found. Starting from scratch.")
    actors.append(actor)
    actor_optimizers.append(optim.Adam(actor.parameters(), lr=actor_lr))

#One shared central critic
critic_path = os.path.join(_PATHS, "CTDECritic.pth")
central_critic = CentralCritic(global_state_dim)
if os.path.exists(critic_path):
    print(f"Loading existing central critic from {critic_path}...")
    central_critic.load_state_dict(torch.load(critic_path))
else:
    print("Central critic: no existing model found. Starting from scratch.")
critic_optimizer = optim.Adam(central_critic.parameters(), lr=critic_lr)

wandb.init(
    project="rl-abm",
    name=f"ctde_mappo_{n_agents}agent",
    config={
        "architecture": "CTDE_MAPPO",
        "obs_type": "minimal_2obs",
        "state_dim": state_dim, "action_dim": action_dim,
        "global_state_dim": global_state_dim,
        "n_agents": n_agents,
        "total_episodes": total_episodes,
        "episode_length": 500, "warmup_steps": 15,
        "actor_lr": actor_lr, "critic_lr": critic_lr,
        "gamma": gamma, "gae_lambda": gae_lambda,
        "ppo_epochs": 10, "clip_range": 0.2, "grad_clip": 0.5,
        "W": 1000, "F": 10, "N": 4,
        "reward": "profit_plus_competitive_bonus",
        "critic_input": "all_agents_obs_concat",
    },
)

per_agent_history = [
    {"agent_profit": [], "agent_price": [], "sold": [], "unmet": []}
    for _ in range(n_agents)
]
history = {"avg_rl_profit": [], "market_profit": [], "market_price": [], "rl_price_std": []}


def run_episode():
    obs_all = env.reset()
    #Buffers: global state for critic, local state for each actor
    buffers = {i: {"local_states": [], "global_states": [], "actions": [], "log_probs": [], "rewards": [], "values": []}
               for i in range(n_agents)}
    ep_res = [{"p_a": [], "p_ap": [], "s": [], "u": []} for _ in range(n_agents)]
    ep_agg = {"p_m": [], "p_mp": []}

    for t in range(500):
        is_warm = (t < 15)

        #Global state: all agents' obs concatenated
        global_state = torch.FloatTensor(obs_all.flatten())

        action_tensors = [None] * n_agents
        log_ps = [None] * n_agents

        #Each actor samples from local obs
        for i in range(n_agents):
            action_tensor, log_p = actors[i].get_action(obs_all[i])
            action_tensors[i] = action_tensor
            log_ps[i] = log_p

        #Shared critic evaluates global state
        with torch.no_grad():
            val = central_critic(global_state)

        if is_warm:
            act = []
        else:
            act = []
            for i in range(n_agents):
                a_np = torch.sigmoid(action_tensors[i]).detach().numpy()
                act.append((a_np[0] * 0.4 + 0.8, a_np[1] * 0.4 + 0.8))

        next_obs_all, rewards, profits, avg_h, solds, unmets = env.step(act, is_warmup=is_warm)

        #Skip warmup from training buffer
        if not is_warm:
            for i in range(n_agents):
                buffers[i]["local_states"].append(torch.FloatTensor(obs_all[i]))
                buffers[i]["global_states"].append(global_state)
                buffers[i]["actions"].append(action_tensors[i])
                buffers[i]["log_probs"].append(log_ps[i])
                buffers[i]["rewards"].append(rewards[i])
                buffers[i]["values"].append(val)

        for i in range(n_agents):
            ep_res[i]["p_a"].append(profits[i])
            ep_res[i]["p_ap"].append(float(env.c_firms[i].P))
            ep_res[i]["s"].append(solds[i])
            ep_res[i]["u"].append(unmets[i])
        ep_agg["p_m"].append(avg_h)
        ep_agg["p_mp"].append(float(env.model.agg.price))

        obs_all = next_obs_all

    #Update actors and critic
    for i in range(n_agents):
        b = buffers[i]
        local_states = torch.stack(b["local_states"]).detach()
        global_states = torch.stack(b["global_states"]).detach()
        actions = torch.stack(b["actions"]).detach()
        old_log_probs = torch.stack(b["log_probs"]).detach()
        old_values = torch.stack(b["values"]).squeeze().detach()

        #GAE using shared critic values
        rewards_t = torch.FloatTensor(b["rewards"])
        advantages = torch.zeros_like(rewards_t)
        gae_val = 0.0
        for t in reversed(range(len(b["rewards"]))):
            next_value = old_values[t + 1] if t + 1 < len(b["rewards"]) else 0.0
            delta = rewards_t[t] + gamma * next_value - old_values[t]
            gae_val = delta + gamma * gae_lambda * gae_val
            advantages[t] = gae_val
        returns = (advantages + old_values).detach()

        #Advantage normalization
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = advantages.detach()

        #PPO optimization loop: 10 epochs per agent per episode
        for _ in range(10):
            mu, std = actors[i].forward(local_states)
            new_dist = dist.Normal(mu, std)
            new_log_probs = new_dist.log_prob(actions)

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages.unsqueeze(-1)
            surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages.unsqueeze(-1)

            #Per-dim entropy weighting (matching phase 1)
            entropy_per_dim = new_dist.entropy()
            entropy_weights = torch.tensor([0.001, 0.01])
            entropy = (entropy_per_dim * entropy_weights).mean()
            actor_loss = -torch.min(surr1, surr2).mean() - entropy

            #Critic loss: global state → returns
            critic_pred = central_critic(global_states).squeeze()
            critic_loss = nn.MSELoss()(critic_pred, returns)

            #Update actor
            actor_optimizers[i].zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actors[i].parameters(), 0.5)
            actor_optimizers[i].step()

            #Update shared critic
            critic_optimizer.zero_grad()
            (0.5 * critic_loss).backward()
            nn.utils.clip_grad_norm_(central_critic.parameters(), 0.5)
            critic_optimizer.step()

    return ep_res, ep_agg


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
            log_dict[f"agent_{i}_action_std"] = torch.exp(actors[i].log_std).mean().item()
        wandb.log(log_dict)

        if (ep + 1) % 100 == 0:
            agent_str = " | ".join([f"A{i}: {per_agent_history[i]['agent_profit'][-1]:.0f}" for i in range(n_agents)])
            print(f"Ep {ep + 1} | {agent_str} | H: {history['market_profit'][-1]:.0f}")

except KeyboardInterrupt:
    print(f"\n--- Interrupted after {len(history['avg_rl_profit'])} episodes. Saving and plotting... ---")

#Save models
for i in range(n_agents):
    torch.save(actors[i].state_dict(), actor_paths[i])
    print(f"Actor {i} saved to {actor_paths[i]}")
torch.save(central_critic.state_dict(), critic_path)
print(f"Central critic saved to {critic_path}")
wandb.finish()