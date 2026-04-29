import numpy as np

# --- "Action constants: UP=0, DOWN=1, LEFT=2, RIGHT=3" ---
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
NUM_ACTIONS = 4

# --- "Direction vectors corresponding to each action" ---
ACTION_DELTAS = {
    UP:    (-1,  0),
    DOWN:  ( 1,  0),
    LEFT:  ( 0, -1),
    RIGHT: ( 0,  1),
}

# --- "Terrain type constants" ---
GREEN    = "G"
SLIPPERY = "S"
BOG      = "B"
CLIFF    = "C"
GOAL     = "E"

# --- "Grid layout as specified: 6x6 with terrain codes" ---
GRID_LAYOUT = [
    ["G", "B", "B", "S", "S", "S"],
    ["G", "S", "B", "S", "B", "S"],
    ["G", "G", "S", "S", "B", "S"],
    ["C", "G", "G", "B", "S", "S"],
    ["C", "C", "G", "G", "S", "B"],
    ["C", "C", "G", "G", "G", "E"],
]


class GridWorld:
    """
    # --- "6x6 gridworld with green, slippery, bog, cliff, and goal terrain" ---
    """

    def __init__(self, gamma=0.99, p_slip=0.2):
        self.rows = 6
        self.cols = 6
        self.gamma = gamma
        self.p_slip = p_slip
        self.grid = GRID_LAYOUT
        self.start = (0, 0)
        self.goal = (5, 5)
        self.state = None

    def reset(self):
        """# --- "Reset the agent to the start position" ---"""
        self.state = self.start
        return self.state

    def _clamp(self, row, col):
        """# --- "Clamp coordinates to stay within grid bounds" ---"""
        return (max(0, min(self.rows - 1, row)), max(0, min(self.cols - 1, col)))

    def step(self, action):
        """
        # --- "Execute one action and return (next_state, reward, done)" ---

        Slip mechanic: check if the ONE-STEP destination is slippery.
        If so, with probability p_slip the agent overshoots by one extra cell.
        Then the effects of the FINAL destination cell are applied.
        """
        r, c = self.state
        dr, dc = ACTION_DELTAS[action]

        # --- "Compute one-step destination (clamped to grid)" ---
        one_r, one_c = self._clamp(r + dr, c + dc)

        # --- "Check if the one-step cell is slippery" ---
        if self.grid[one_r][one_c] == SLIPPERY and np.random.random() < self.p_slip:
            # --- "Overshoot: try to move one more step in the same direction" ---
            two_r, two_c = self._clamp(one_r + dr, one_c + dc)
            final_r, final_c = two_r, two_c
        else:
            final_r, final_c = one_r, one_c

        # --- "Determine reward and terminal status from the final cell" ---
        cell = self.grid[final_r][final_c]

        if cell == CLIFF:
            reward = -100
            done = True
        elif cell == GOAL:
            reward = 10
            done = True
        elif cell == BOG:
            reward = -5
            done = False
        else:
            # --- "Green or slippery: no reward" ---
            reward = 0
            done = False

        self.state = (final_r, final_c)
        return self.state, reward, done
