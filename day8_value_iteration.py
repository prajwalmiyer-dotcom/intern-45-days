
# ============================================================
# DAY 8: VALUE ITERATION ON A SMALL GRID WORLD (MDP)
# ============================================================

import numpy as np

# ------------------------------------------------------------
# 1. DEFINE THE GRID WORLD
# ------------------------------------------------------------

ROWS = 4
COLS = 4

START = (0, 0)
GOAL = (3, 3)
PENALTY = (1, 1)

ACTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1)
}

GAMMA = 0.9
THETA = 0.0001

# Rewards
STEP_REWARD = -1
GOAL_REWARD = 10
PENALTY_REWARD = -10

# Initialize state values
values = np.zeros((ROWS, COLS))

# Terminal states
TERMINAL_STATES = [GOAL, PENALTY]


# ------------------------------------------------------------
# 2. DEFINE HOW THE ENVIRONMENT WORKS
# ------------------------------------------------------------

def get_next_state(state, action):
    """Return the next position after taking an action."""

    row, col = state
    dr, dc = ACTIONS[action]

    new_row = row + dr
    new_col = col + dc

    # Prevent movement outside the grid
    if not (0 <= new_row < ROWS and 0 <= new_col < COLS):
        return state

    return (new_row, new_col)


def get_reward(next_state):
    """Return reward for entering the next state."""

    if next_state == GOAL:
        return GOAL_REWARD

    if next_state == PENALTY:
        return PENALTY_REWARD

    return STEP_REWARD


# ------------------------------------------------------------
# 3. VALUE ITERATION
# ------------------------------------------------------------

def value_iteration():

    global values

    iteration = 0

    while True:

        new_values = values.copy()
        max_change = 0

        for row in range(ROWS):
            for col in range(COLS):

                state = (row, col)

                # Do not update terminal states
                if state in TERMINAL_STATES:
                    new_values[row, col] = 0
                    continue

                action_values = []

                # Calculate value for every possible action
                for action in ACTIONS:

                    next_state = get_next_state(state, action)

                    reward = get_reward(next_state)

                    next_value = values[
                        next_state[0],
                        next_state[1]
                    ]

                    q_value = reward + GAMMA * next_value

                    action_values.append(q_value)

                # Choose the action with maximum value
                best_value = max(action_values)

                new_values[row, col] = best_value

                change = abs(
                    new_values[row, col] - values[row, col]
                )

                max_change = max(max_change, change)

        values = new_values.copy()
        iteration += 1

        if max_change < THETA:
            break

    return iteration


# ------------------------------------------------------------
# 4. EXTRACT THE OPTIMAL POLICY
# ------------------------------------------------------------

def get_policy():

    policy = {}

    for row in range(ROWS):
        for col in range(COLS):

            state = (row, col)

            if state == GOAL:
                policy[state] = "GOAL"
                continue

            if state == PENALTY:
                policy[state] = "PENALTY"
                continue

            best_action = None
            best_value = float("-inf")

            for action in ACTIONS:

                next_state = get_next_state(state, action)

                reward = get_reward(next_state)

                next_value = values[
                    next_state[0],
                    next_state[1]
                ]

                q_value = reward + GAMMA * next_value

                if q_value > best_value:
                    best_value = q_value
                    best_action = action

            policy[state] = best_action

    return policy


# ------------------------------------------------------------
# 5. DISPLAY RESULTS
# ------------------------------------------------------------

print("=" * 55)
print("DAY 8: VALUE ITERATION - GRID WORLD")
print("=" * 55)

iterations = value_iteration()

policy = get_policy()

print("\nGRID WORLD:")
print("S = Start")
print("G = Goal")
print("P = Penalty")
print("A = Normal state")

for row in range(ROWS):

    for col in range(COLS):

        state = (row, col)

        if state == START:
            symbol = " S "
        elif state == GOAL:
            symbol = " G "
        elif state == PENALTY:
            symbol = " P "
        else:
            symbol = " A "

        print(symbol, end="")

    print()

# ------------------------------------------------------------
# 6. PRINT STATE VALUES
# ------------------------------------------------------------

print("\nSTATE VALUE TABLE:")

for row in range(ROWS):
    for col in range(COLS):
        print(f"{values[row, col]:7.2f}", end=" ")
    print()

# ------------------------------------------------------------
# 7. PRINT OPTIMAL POLICY
# ------------------------------------------------------------

ARROWS = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→",
    "GOAL": "G",
    "PENALTY": "P"
}

print("\nOPTIMAL POLICY:")

for row in range(ROWS):

    for col in range(COLS):

        state = (row, col)

        if state == START:
            print(" S ", end="")
        else:
            print(
                f" {ARROWS[policy[state]]} ",
                end=""
            )

    print()

# ------------------------------------------------------------
# 8. FINAL RESULTS
# ------------------------------------------------------------

print("\nPROJECT DETAILS")
print("Number of rows:", ROWS)
print("Number of columns:", COLS)
print("Starting state:", START)
print("Goal state:", GOAL)
print("Penalty state:", PENALTY)
print("Discount factor:", GAMMA)
print("Value iteration count:", iterations)

print("\nDAY 8 COMPLETED SUCCESSFULLY!")
