import numpy as np
from Environment import NUM_ACTIONS

class BaseAgent:
    #Base class with epsilon-greedy logic and Q-table
    def __init__(self, rows, cols, epsilon=0.1, alpha=0.1, gamma=0.99):
        self.rows = rows
        self.cols = cols
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        #Q-table initialised to zeros
        self.q_table = np.zeros((rows, cols, NUM_ACTIONS))

    def epsilon_greedy(self, state):
        #Action selection with epsilon-greedy policy
        if np.random.random() < self.epsilon:
            return np.random.randint(NUM_ACTIONS)
        r, c = state
        return int(np.argmax(self.q_table[r, c]))

    def greedy_action(self, state):
        #Returns greedy action for current state
        r, c = state
        return int(np.argmax(self.q_table[r, c]))

    def max_q(self, state):
        #Returns maximum Q-value for current state for Q-Learning
        r, c = state
        return np.max(self.q_table[r, c])

class MCAgent(BaseAgent):
    def __init__(self, rows, cols, epsilon=0.1, alpha=0.1, gamma=0.99,
                 max_steps=1000):
        super().__init__(rows, cols, epsilon, alpha, gamma)
        self.max_steps = max_steps
        self.returns_count = np.zeros((rows, cols, NUM_ACTIONS))

    def generate_episode(self, env):
        #Run one full episode
        state = env.reset()
        episode = []
        history = []
        for _ in range(self.max_steps):
            history.append(state)

            #Cycle-escape mechanism: Checks whether agent is cycling
            in_cycle = (
                (len(history) >= 3
                 and history[-1] == history[-2] == history[-3])
                or
                (len(history) >= 4
                 and history[-1] == history[-3]
                 and history[-2] == history[-4])
            )

            #Escapes the cycle (if in one) by taking a random action
            if in_cycle:
                action = np.random.randint(NUM_ACTIONS)
            else:
                action = self.epsilon_greedy(state)

            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            state = next_state
            if done:
                break
        return episode

    def update(self, episode):
        G = 0.0
        #Walk backwards through episode to compute returns
        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]
            G = self.gamma * G + reward
            r, c = state
            self.returns_count[r, c, action] += 1
            n = self.returns_count[r, c, action]
            #Incremental mean: Q = Q + (1/n)(G - Q)
            self.q_table[r, c, action] += (1.0 / n) * (G - self.q_table[r, c, action])

    def train_episode(self, env):
        #Generate episode, update Q-values, return total reward
        episode = self.generate_episode(env)
        self.update(episode)
        total_reward = sum(r for _, _, r in episode)
        return total_reward

class SARSAAgent(BaseAgent):
    def __init__(self, rows, cols, epsilon=0.1, alpha=0.1, gamma=0.99,
                 max_steps=1000):
        super().__init__(rows, cols, epsilon, alpha, gamma)
        self.max_steps = max_steps

    def train_episode(self, env):
        #Run one episode, return cumulative reward (no cycling check)
        state = env.reset()
        action = self.epsilon_greedy(state)
        total_reward = 0.0

        for _ in range(self.max_steps):
            next_state, reward, done = env.step(action)
            total_reward += reward

            if done:
                #Final update in terminal state
                r, c = state
                self.q_table[r, c, action] += self.alpha * (
                    reward - self.q_table[r, c, action]
                )
                break

            next_action = self.epsilon_greedy(next_state)
            nr, nc = next_state
            r, c = state

            #SARSA update (uses Q(s', a') where a' is from policy)
            td_target = reward + self.gamma * self.q_table[nr, nc, next_action]
            self.q_table[r, c, action] += self.alpha * (
                td_target - self.q_table[r, c, action]
            )

            state = next_state
            action = next_action

        return total_reward

class QLearningAgent(BaseAgent):
    def __init__(self, rows, cols, epsilon=1.0, alpha=0.1, gamma=0.99,
                 max_steps=1000, total_episodes=5000):
        super().__init__(rows, cols, epsilon, alpha, gamma)
        self.max_steps = max_steps
        self.total_episodes = total_episodes
        self.episode_count = 0
        self.decay_rate = 1.0 / (total_episodes - 1)

    def train_episode(self, env):
        #Run one episode, return cumulative reward
        if self.episode_count >= self.total_episodes - 100:
            self.epsilon = 0.0
        else:
            self.epsilon = max(0.0, 1.0 - self.decay_rate * self.episode_count)
        self.episode_count += 1
        state = env.reset()
        total_reward = 0.0

        for _ in range(self.max_steps):
            action = self.epsilon_greedy(state)
            next_state, reward, done = env.step(action)
            total_reward += reward

            r, c = state

            if done:
                #Final update in terminal state
                self.q_table[r, c, action] += self.alpha * (
                    reward - self.q_table[r, c, action]
                )
                break

            #Q-Learning update (uses max over Q(s', .) - off-policy)
            td_target = reward + self.gamma * self.max_q(next_state)
            self.q_table[r, c, action] += self.alpha * (
                td_target - self.q_table[r, c, action]
            )

            state = next_state

        return total_reward
