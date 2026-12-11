import math
import random
from multiprocessing import Pool

import numpy as np
import pandas as pd

import strategies
from detector import type_b_ping, update_type_b
from question2 import table_group
from search import bfs
from simulation import ALPHA, D, MAX_ACTIONS, SEED, open_mask, setup_trial

# this file is the bonus question. it splits the question 2 lookup table by the action my bot took after each state,
# a short step to a neighbor or a long walk, which is what the model learned about the two actions from watching my
# bot. then it checks that with a coin, at a few random detections of each test search a fair coin picks the action
# instead of my bot, a step to the warmest neighbor or a walk to the most likely cell, and my bot takes over after that

TRAIN_SHIPS = 800
PICKS = 10   # how many detections where my bot steps, and how many where it walks, are picked in every test search


# returns the action my bot took after every state of its searches, step when the next state is next to it, walk
# when it is further away, and none for the last state of a search
def my_actions(states):
    actions = []
    for i in range(len(states)):
        row = states[i]
        action = None
        if row[1] == "mine" and i + 1 < len(states) and states[i + 1][0] == row[0] and states[i + 1][1] == "mine":
            if abs(states[i + 1][2] - row[2]) + abs(states[i + 1][3] - row[3]) > 1:
                action = "walk"
            else:
                action = "step"
        actions.append(action)
    return actions


# returns the observed table, for every group of the question 2 table the number of training states and the average
# moves left after a step and after a walk, and the walk average minus the step average
def observed_table(states, actions, tops):
    sums = {"step": [], "walk": []}
    counts = {"step": [], "walk": []}
    for group in range(len(tops)):
        for action in ["step", "walk"]:
            sums[action].append(0)
            counts[action].append(0)
    for i in range(len(states)):
        if actions[i] is not None and states[i][0] < TRAIN_SHIPS:
            group = table_group(tops, states[i][8])
            sums[actions[i]][group] += states[i][6]
            counts[actions[i]][group] += 1
    table = []
    for group in range(len(tops)):
        step_average = sums["step"][group] / counts["step"][group]
        walk_average = sums["walk"][group] / counts["walk"][group]
        table.append([group + 1, counts["step"][group], round(step_average, 1), counts["walk"][group],
                      round(walk_average, 1), round(walk_average - step_average, 1)])
    return table


# returns the open neighbor of position with the most warmth, even if it is not warmer than position
def warmest_neighbor(ship, prob, position):
    best = None
    best_warmth = -1
    for cell in ship.neighbors(position):
        cell_warmth = strategies.warmth(prob, cell, ALPHA)
        if cell_warmth > best_warmth:
            best = cell
            best_warmth = cell_warmth
    return best


# runs my bot like run_episode in simulation.py, except that at detection number forced the coin's action is taken,
# a step to the warmest neighbor or a walk to the most likely cell. returns the total moves of the search
def run_forced_episode(ship, bot_start, lost, seed, forced, action):
    np.random.seed(seed)
    prob = open_mask(ship)
    prob = prob / prob.sum()
    position = bot_start
    moves = 0
    readings = 0
    while moves + readings < MAX_ACTIONS:
        readings += 1
        if position == lost:
            break
        ping = type_b_ping(position, lost, ALPHA)
        prob = update_type_b(prob, position, ping, ALPHA)
        if readings == forced and action == "step":
            target = warmest_neighbor(ship, prob, position)
        elif readings == forced and action == "walk":
            target = strategies.baseline_b(ship, prob, position)
        else:
            target = strategies.my_b(ship, prob, position, ALPHA)
        path = bfs(ship, position, target, set())
        moves += len(path) - 1
        position = target
    return moves


# runs one forced search, job has the ship, the detection number, my bot's own action there, the coin's action and the
# moves so far at that detection, and returns the job with the moves left after the coin's action added
def run_job(job):
    ship_number, forced, own_action, coin_action, moves_so_far, group = job
    ship, bot_start, lost = setup_trial(D, ship_number)
    moves = run_forced_episode(ship, bot_start, lost, SEED + ship_number, forced, coin_action)
    return list(job) + [moves - moves_so_far]


# returns the jobs of the coin experiment, in every test search up to 10 random detections where my bot steps and
# up to 10 where it walks, each with a fair coin for the action
def coin_jobs(states, actions, tops):
    choices = {}   # the states of every test search where my bot steps and where it walks
    for i in range(len(states)):
        if states[i][0] >= TRAIN_SHIPS and actions[i] is not None:
            if states[i][0] not in choices:
                choices[states[i][0]] = {"step": [], "walk": []}
            choices[states[i][0]][actions[i]].append(i)
    jobs = []
    for ship_number in range(TRAIN_SHIPS, 1000):
        coin = random.Random(ship_number)
        for own_action in ["step", "walk"]:
            picked = choices[ship_number][own_action]
            if len(picked) > PICKS:
                picked = coin.sample(picked, PICKS)
            for i in picked:
                if coin.random() < 0.5:
                    coin_action = "walk"
                else:
                    coin_action = "step"
                jobs.append([ship_number, states[i][5], own_action, coin_action, states[i][4],
                             table_group(tops, states[i][8])])
    return jobs


# returns the average and the standard error of the average of a list of numbers
def average_and_error(values):
    average = sum(values) / len(values)
    spread = 0
    for value in values:
        spread += (value - average) ** 2
    spread = spread / (len(values) - 1)
    return average, math.sqrt(spread / len(values))


# returns one row of the summary for the detections where my bot takes own_action, how often the model prefers the
# other action on the test searches, what the model says about walk minus step, and what the coin measured
def summary_row(own_action, states, actions, observed, results, tops):
    decisions = 0
    other = 0
    for i in range(len(states)):
        if actions[i] == own_action and states[i][0] >= TRAIN_SHIPS:
            decisions += 1
            difference = observed[table_group(tops, states[i][8])][5]
            if (own_action == "walk" and difference > 0) or (own_action == "step" and difference < 0):
                other += 1
    said = 0
    lefts = {"step": [], "walk": []}
    for row in results:
        if row[2] == own_action:
            said += observed[row[5]][5]
            lefts[row[3]].append(row[6])
    walk_average, walk_error = average_and_error(lefts["walk"])
    step_average, step_error = average_and_error(lefts["step"])
    return [own_action, decisions, other, len(lefts["walk"]) + len(lefts["step"]),
            round(said / (len(lefts["walk"]) + len(lefts["step"])), 1), len(lefts["walk"]), round(walk_average, 1),
            len(lefts["step"]), round(step_average, 1), round(walk_average - step_average, 1),
            round(math.sqrt(walk_error ** 2 + step_error ** 2), 1)]


# builds the observed table, runs the coin experiment on the test ships with the pool, and saves bonus_observed.csv,
# bonus_coin.csv and bonus_summary.csv in the results folder
def main():
    states = pd.read_csv("results/states.csv").values.tolist()
    tops = []   # the biggest value of every group of the question 2 table
    for row in pd.read_csv("results/q2_table.csv").values.tolist():
        tops.append(row[2])
    actions = my_actions(states)
    observed = observed_table(states, actions, tops)
    pd.DataFrame(observed, columns=["group", "step states", "step average", "walk states", "walk average",
                                    "walk minus step"]).to_csv("results/bonus_observed.csv", index=False)

    jobs = coin_jobs(states, actions, tops)
    print(f"Running {len(jobs)} coin searches")
    with Pool() as pool:
        results = pool.map(run_job, jobs)
    pd.DataFrame(results, columns=["ship", "detection", "my action", "coin action", "moves so far", "group",
                                   "moves left"]).to_csv("results/bonus_coin.csv", index=False)

    summary = []
    for own_action in ["step", "walk"]:
        summary.append(summary_row(own_action, states, actions, observed, results, tops))
    pd.DataFrame(summary, columns=["where my bot would", "test decisions", "model prefers the other action",
                                   "coin searches", "model says walk minus step", "coin walks", "moves left after walk",
                                   "coin steps", "moves left after step", "measured walk minus step",
                                   "standard error"]).to_csv("results/bonus_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
