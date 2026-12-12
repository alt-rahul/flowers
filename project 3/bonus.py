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

# this file reads the states file and the q2 table file. it splits the question 2 table by the action my bot took after
# each state. it runs the coin experiment on the test ships with the pool and saves the bonus tables in the results
# folder

TRAIN_SHIPS = 800
PICKS = 10   # the most detections picked in every test search where my bot steps. also the most where it walks


# takes the rows of the states file. returns a list with the action my bot took after every state. the action is step
# when the next state is next to it and walk when it is further away. it is none for the last state of a search and for
# baseline states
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


# takes the rows of the states file and the actions. also takes the biggest value of every group. returns one row for
# every group with the number of training states and the average moves left after a step. also the average moves left
# after a walk and the walk average minus the step average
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


# takes the ship and the probability array. also takes a position. returns the open neighbor of the position with the
# most warmth even if it is not warmer than the position
def warmest_neighbor(ship, prob, position):
    best = None
    best_warmth = -1
    for cell in ship.neighbors(position):
        cell_warmth = strategies.warmth(prob, cell, ALPHA)
        if cell_warmth > best_warmth:
            best = cell
            best_warmth = cell_warmth
    return best


# takes the ship and the two starting cells. also takes the seed and a detection number. also takes an action. runs my
# bot like run episode in the simulation file except that at that detection it takes the given action. the action is a
# step to the warmest neighbor or a walk to the most likely cell. returns the total moves of the search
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


# takes a job. a job is a list with the ship number and the detection number. it also has the action of my bot there and
# the action of the coin. also the moves so far and the group. runs the forced search and returns the job with the moves
# left added at the end
def run_job(job):
    ship_number = job[0]
    forced = job[1]
    coin_action = job[3]
    moves_so_far = job[4]
    ship, bot_start, lost = setup_trial(D, ship_number)
    moves = run_forced_episode(ship, bot_start, lost, SEED + ship_number, forced, coin_action)
    return job + [moves - moves_so_far]


# takes the rows of the states file and the actions. also takes the biggest value of every group. returns the list of
# jobs. every test search gets up to 10 random detections where my bot steps and up to 10 where it walks. each one gets
# a coin action
def coin_jobs(states, actions, tops):
    choices = {}   # for every test ship the states where my bot steps and the states where it walks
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


# takes a list of numbers. returns their average and the standard error of the average
def average_and_error(values):
    average = sum(values) / len(values)
    spread = 0
    for value in values:
        spread += (value - average) ** 2
    spread = spread / (len(values) - 1)
    return average, math.sqrt(spread / len(values))


# takes an action of my bot and the rows of the states file. also takes the actions and the observed table. also takes
# the coin results and the biggest value of every group. returns one row of the summary for the detections where my bot
# takes that action. the row has how often the observed table prefers the other action and its average walk minus step.
# it also has what the coin measured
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


# reads the states file and the q2 table file. builds the observed table and runs the coin jobs with the pool. saves the
# bonus observed file and the bonus coin file in the results folder. also saves the bonus summary file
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
