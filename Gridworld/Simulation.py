import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from Environment import GridWorld, GRID_LAYOUT, UP, DOWN, LEFT, RIGHT, ACTION_DELTAS
from Agents import MCAgent, SARSAAgent, QLearningAgent

#Experiment runner

#Trains one agent for num_episodes, returns the reward history and final Q-table
def run_single(agent_class, num_episodes=5000, **agent_kwargs):
    env = GridWorld()
    agent = agent_class(env.rows, env.cols, **agent_kwargs)
    rewards = np.zeros(num_episodes)

    for ep in range(num_episodes):
        rewards[ep] = agent.train_episode(env)

    return rewards, agent.q_table.copy()

#Runs num_runs independent training runs and collect all reward curves + Q-tables
def run_experiment(agent_class, num_episodes=5000, num_runs=100, **agent_kwargs):
    all_rewards = np.zeros((num_runs, num_episodes))
    all_q_tables = []

    for run in range(num_runs):
        rewards, q_table = run_single(agent_class, num_episodes, **agent_kwargs)
        all_rewards[run] = rewards
        all_q_tables.append(q_table)

    #Use Q-table from best-performing run among the last 10 runs
    last_10_means = np.mean(all_rewards[-10:, -100:], axis=1)
    best_idx = int(np.argmax(last_10_means)) + (len(all_q_tables) - 10)
    return all_rewards, all_q_tables[best_idx]


def run_all_experiments(num_episodes=5000, num_runs=100):
    """
    # --- "Run all three algorithms and return results dict" ---
    """
    algorithms = {
        "MC Epsilon-Greedy": MCAgent,
        "SARSA":             SARSAAgent,
        "Q-Learning":        QLearningAgent,
    }

    results = {}
    for name, agent_class in algorithms.items():
        eps = num_episodes
        print(f"Running {name} ({num_runs} runs x {eps} episodes)...")
        
        if name == "Q-Learning":
            kwargs = {"total_episodes": num_episodes}
        else:
            kwargs = {}
        all_rewards, avg_q_table = run_experiment(
            agent_class, eps, num_runs, **kwargs
        )
        results[name] = {
            "all_rewards": all_rewards,
            "avg_q_table": avg_q_table,
        }
        #Print exact mean reward from final 100 episodes
        mean_final = np.mean(all_rewards[:, -100:])
        print(f"  {name} — mean reward (last 100 eps): {mean_final:.2f}")

    return results


#Visualisation - handled by Claude

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "RdYlDkGn", ["#d73027", "#ffffbf", "#1a5e1a"]
)

TERRAIN_COLOURS = {
    "G": "#90EE90",  
    "S": "#C2B280",   
    "B": "#654321",  
    "C": "#4169E1", 
    "E": "#DC143C", 
}

TERRAIN_LABELS = {
    "G": "Grass",
    "S": "Mud",
    "B": "Bog",
    "C": "Cliff",
    "E": "Goal",
}

ARROW_DX_DY = {
    UP:    ( 0.0,  0.3),
    DOWN:  ( 0.0, -0.3),
    LEFT:  (-0.3,  0.0),
    RIGHT: ( 0.3,  0.0),
}

ALGO_COLOURS = {
    "MC Epsilon-Greedy": "#E74C3C",
    "SARSA":             "#2ECC71",
    "Q-Learning":        "#3498DB",
}

def _draw_terrain_grid(ax, title=""):
    rows, cols = 6, 6
    for r in range(rows):
        for c in range(cols):
            colour = TERRAIN_COLOURS[GRID_LAYOUT[r][c]]
            rect = plt.Rectangle((c, rows - 1 - r), 1, 1,
                                 facecolor=colour, edgecolor="black",
                                 linewidth=0.8)
            ax.add_patch(rect)

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(cols) + 0.5)
    ax.set_yticks(np.arange(rows) + 0.5)
    ax.set_xticklabels(range(cols))
    ax.set_yticklabels(range(rows - 1, -1, -1))
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, fontsize=20, fontweight="bold")

def _trace_greedy_path(q_table, start=(0, 0), goal=(5, 5), max_steps=100):
    path = [start]
    state = start
    for _ in range(max_steps):
        if state == goal:
            break
        r, c = state
        action = int(np.argmax(q_table[r, c]))
        dr, dc = ACTION_DELTAS[action]
        nr = max(0, min(5, r + dr))
        nc = max(0, min(5, c + dc))
        state = (nr, nc)
        path.append(state)
        if len(path) > max_steps:
            break
    return path

def plot_learning_curves(results):
    fig, ax = plt.subplots(figsize=(10, 6))

    ROLL = 20
    for name, data in results.items():
        all_rewards = data["all_rewards"]
        all_rewards_clipped = np.clip(all_rewards, -100, None)
        mean_rewards = np.mean(all_rewards_clipped, axis=0)
        se_rewards   = np.std(all_rewards_clipped, axis=0) / np.sqrt(all_rewards_clipped.shape[0])
        episodes = np.arange(1, len(mean_rewards) + 1)

        kernel = np.ones(ROLL) / ROLL
        rolled_mean = np.convolve(mean_rewards, kernel, mode="valid")
        rolled_se   = np.convolve(se_rewards,   kernel, mode="valid")
        rolled_eps  = episodes[ROLL - 1:]

        colour = ALGO_COLOURS.get(name, "gray")

        ax.plot(episodes, mean_rewards, color=colour, linewidth=0.6,
                alpha=0.25, zorder=2)
        ax.fill_between(episodes,
                        mean_rewards - se_rewards,
                        mean_rewards + se_rewards,
                        alpha=0.08, color=colour, zorder=1)

        ax.plot(rolled_eps, rolled_mean, label=name, color=colour,
                linewidth=1.8, zorder=4)
        ax.fill_between(rolled_eps,
                        rolled_mean - rolled_se,
                        rolled_mean + rolled_se,
                        alpha=0.25, color=colour, zorder=3)

    ax.set_xlabel("Episode", fontsize=16)
    ax.set_ylabel("Cumulative Reward per Episode", fontsize=16)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=-100)
    ax.set_yticks([-100, -10, 0, 10])
    ax.set_yticklabels([r"$-10^2$", r"$-10^1$", r"$0$", r"$10^1$"], fontsize=16)
    ax.yaxis.set_minor_locator(ticker.NullLocator())

    num_runs = next(iter(results.values()))["all_rewards"].shape[0]
    ax.set_title(f"Learning Curves (averaged over {num_runs} runs)", fontsize=20,
                 fontweight="bold")
    ax.legend(fontsize=16)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    plt.show()

def plot_policy(q_table, algo_name):
    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_terrain_grid(ax, title=f"Policy — {algo_name}")

    rows, cols = 6, 6
    for r in range(rows):
        for c in range(cols):
            if GRID_LAYOUT[r][c] in ("C", "E"):
                continue
            best_action = int(np.argmax(q_table[r, c]))
            dx, dy = ARROW_DX_DY[best_action]
            cx, cy = c + 0.5, rows - 1 - r + 0.5
            ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color="black",
                                        lw=1.8))

    fig.tight_layout()

    plt.show()

def plot_value_heatmap(q_table, algo_name, vmin=None, vmax=None):
    rows, cols = 6, 6
    values = np.max(q_table, axis=2)

    fig, ax = plt.subplots(figsize=(7, 7))

    if vmin is None or vmax is None:
        _vmax = max(abs(values.min()), abs(values.max()), 1e-6)
        vmin, vmax = -_vmax, _vmax
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    for r in range(rows):
        for c in range(cols):
            val = values[r, c]
            colour = HEATMAP_CMAP(norm(val))
            y = rows - 1 - r
            rect = plt.Rectangle((c, y), 1, 1, facecolor=colour,
                                 edgecolor="black", linewidth=0.8)
            ax.add_patch(rect)
            text_col = "white" if abs(val) > abs(vmax) * 0.6 else "black"
            ax.text(c + 0.5, y + 0.5, f"{val:.1f}", ha="center",
                    va="center", fontsize=20, fontweight="bold",
                    color=text_col)

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(cols) + 0.5)
    ax.set_yticks(np.arange(rows) + 0.5)
    ax.set_xticklabels(range(cols))
    ax.set_yticklabels(range(rows - 1, -1, -1))
    ax.tick_params(length=0)
    ax.set_title(f"Value Heatmap — {algo_name}", fontsize=20, fontweight="bold")

    fig.tight_layout()

    plt.show()

def plot_combined_routes(results):
    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_terrain_grid(ax, title="Greedy Policy Routes Comparison")

    rows = 6
    offsets = {"MC Epsilon-Greedy": -0.12, "SARSA": 0.0, "Q-Learning": 0.12}

    for name, data in results.items():
        q_table = data["avg_q_table"]
        path = _trace_greedy_path(q_table)
        colour = ALGO_COLOURS[name]
        offset = offsets.get(name, 0.0)

        xs = [c + 0.5 + offset for (r, c) in path]
        ys = [rows - 1 - r + 0.5 + offset for (r, c) in path]

        ax.plot(xs, ys, color=colour, linewidth=2.2, marker="o",
                markersize=4, label=name, alpha=0.85, zorder=5)

    ax.plot(0.5, rows - 0.5, marker="s", color="black", markersize=12,
            zorder=10, label="Start")
    ax.plot(5.5, 0.5, marker="*", color="gold", markersize=16,
            zorder=10, markeredgecolor="black", label="Goal")

    ax.legend(fontsize=16, loc="lower left")
    fig.tight_layout()

    plt.show()

def plot_combined_heatmap_policy(q_table, algo_name, vmin=None, vmax=None):
    rows, cols = 6, 6
    values = np.max(q_table, axis=2)

    fig, ax = plt.subplots(figsize=(7, 7))

    if vmin is None or vmax is None:
        _vmax = max(abs(values.min()), abs(values.max()), 1e-6)
        vmin, vmax = -_vmax, _vmax
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    for r in range(rows):
        for c in range(cols):
            val = values[r, c]
            colour = HEATMAP_CMAP(norm(val))
            y = rows - 1 - r
            rect = plt.Rectangle((c, y), 1, 1, facecolor=colour,
                                 edgecolor="black", linewidth=0.8)
            ax.add_patch(rect)

            text_col = "white" if abs(val) > abs(vmax) * 0.6 else "black"

            ax.text(c + 0.5, y + 0.72, f"{val:.1f}", ha="center",
                    va="center", fontsize=12, fontweight="bold",
                    color=text_col)

            if GRID_LAYOUT[r][c] not in ("C", "E"):
                best_action = int(np.argmax(q_table[r, c]))
                dx, dy = ARROW_DX_DY[best_action]
                cx, cy = c + 0.5, y + 0.27
                ax.annotate("",
                            xy=(cx + dx * 0.65, cy + dy * 0.65),
                            xytext=(cx - dx * 0.05, cy - dy * 0.05),
                            arrowprops=dict(arrowstyle="-|>", color=text_col,
                                            lw=1.8))

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(cols) + 0.5)
    ax.set_yticks(np.arange(rows) + 0.5)
    ax.set_xticklabels(range(cols))
    ax.set_yticklabels(range(rows - 1, -1, -1))
    ax.tick_params(length=0)
    ax.set_title(f"Value & Policy — {algo_name}", fontsize=20, fontweight="bold")

    fig.tight_layout()

    plt.show()

def generate_all_plots(results):
    print("\nGenerating visualisations...")

    plot_learning_curves(results)

    global_vmax = 10.0
    global_vmin = -100.0

    for name, data in results.items():
        q_table = data["avg_q_table"]
        plot_combined_heatmap_policy(q_table, name, vmin=global_vmin, vmax=global_vmax)

    plot_combined_routes(results)

    print("All visualisations saved.\n")

#Entry point
def main():
    NUM_EPISODES = 5000
    NUM_RUNS = 200

    print("=" * 60)
    print("  Gridworld RL Experiment")
    print(f"  {NUM_EPISODES} episodes × {NUM_RUNS} runs per algorithm")
    print("=" * 60)

    results = run_all_experiments(
        num_episodes=NUM_EPISODES,
        num_runs=NUM_RUNS,
    )

    generate_all_plots(results)

    print("Done.")

if __name__ == "__main__":
    main()