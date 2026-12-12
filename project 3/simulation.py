import numpy as np

import strategies
from detector import type_b_ping, update_type_b
from search import bfs
from ship import generate_ship

# this file runs the type B searches from project 2 and records a state right after every detector use where a state is
# the probabilities and the position of the locatorbot. also the moves and detector uses so far. setup trial and open
# mask are copied from the project 2 simulation file

D = 50
ALPHA = 0.1   # the alpha where my type B strategy had the lowest average cost in project 2
SEED = 67     # same seed as project 2 so search i uses seed 67 + i and gives the same moves as in project 2
MAX_ACTIONS = 100000   # a safety limit on moves plus readings same as project 2


# builds the ship with the trials seed shuffles the open cells and returns the ship and the first cell for the
# locatorbot. also the next cell for the lostbot
def setup_trial(D, seed):
    ship = generate_ship(D, seed)
    cells = ship.open_cells()
    np.random.shuffle(cells)
    bot_start = cells[0]
    lost = cells[1]
    return ship, bot_start, lost


# returns a D by D true or false array that is true for every open cell
def open_mask(ship):
    mask = np.zeros((ship.D, ship.D), dtype=bool)
    for row, col in ship.open_cells():
        mask[row, col] = True
    return mask


# returns the cell the strategy picks next baseline is the bot from the project and mine is my warmer colder bot
def pick_target(ship, prob, position, strategy):
    if strategy == "baseline":
        return strategies.baseline_b(ship, prob, position)
    return strategies.my_b(ship, prob, position, ALPHA)


# runs one type B search and returns the list of states and the total moves. also the total readings. every loop runs
# the detector where the locatorbot is and stops if it is in the lostbot cell. also it updates the probabilities with
# the reading and saves the state. also it picks the next cell and walks there with bfs the same way as run search in
# project 2. each state is a list of the probabilities and the position. also the moves so far and the readings so far
def run_episode(ship, bot_start, lost, strategy, seed):
    np.random.seed(seed)
    prob = open_mask(ship)
    prob = prob / prob.sum()
    position = bot_start
    moves = 0
    readings = 0
    states = []

    while moves + readings < MAX_ACTIONS:
        readings += 1
        if position == lost:
            break
        ping = type_b_ping(position, lost, ALPHA)
        prob = update_type_b(prob, position, ping, ALPHA)   # this makes a new array so the saved one never changes
        states.append([prob, position, moves, readings])

        target = pick_target(ship, prob, position, strategy)
        path = bfs(ship, position, target, set())
        moves += len(path) - 1
        position = target

    return states, moves, readings
