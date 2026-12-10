import math
from multiprocessing import Pool

import numpy as np
import pandas as pd

import strategies
from detector import type_b_ping, update_type_b
from features import spread, walking_distance
from models import cluster_averages, k_means, nearest_center
from question2 import CLUSTERS, KMEANS_SEED, TRAIN_SHIPS, load_states, point_stats, scale_points
from search import bfs, map_distance
from simulation import ALPHA, D, MAX_ACTIONS, SEED, open_mask, run_episode, setup_trial

# this file is the bonus question, it uses the question 2 model to check if a different action than the one my bot
# picks needs fewer moves. my bot only walks far when none of its neighbors is warmer, and then it walks to the most
# likely cell. at those long walks the model compares my bots choice with the most likely cells and walks to the one
# it predicts needs the fewest moves. the number of cells it compares is tuned on training ships 600 to 799. to check
# the prediction, my normal bot and the model bot search the same 200 test ships with the same seeds. it is also run
# with the model picking after every reading, once with the question 2 model and once with a model with more clusters

CHOICE_COUNTS = [2, 5, 10, 20, 40, 80]   # how many of the most likely cells the model compares at a long walk
EVERY_STEP_CHOICES = 5   # how many of the most likely cells the model compares when it picks after every reading
BIG_CLUSTERS = 50        # the clusters of the bigger model, to see if picking every step works with more predictions
TUNE_SHIPS = range(600, TRAIN_SHIPS)   # the training ships used to pick the number of cells
TEST_SHIPS = range(TRAIN_SHIPS, 1000)


# returns a question 2 model with this many clusters, the centers and averages of the clusters and the means and
# standard deviations used to scale. with the clusters from question2.py and the same seed it is the exact same model
def build_model(clusters):
    train_points, train_moves, test_points, test_moves = load_states()
    means, stds = point_stats(train_points)
    centers, labels = k_means(scale_points(train_points, means, stds), clusters, KMEANS_SEED)
    averages = cluster_averages(labels, train_moves, clusters)
    return [centers, averages, means, stds]


# returns the moves left the model predicts for my bot when the locatorbot is at position with these probabilities
def predicted_moves(ship, prob, position, model):
    centers, averages, means, stds = model
    dist = map_distance(ship, [position], set())
    point = ((walking_distance(prob, dist) - means[0]) / stds[0], (spread(prob, 0.9) - means[1]) / stds[1])
    return averages[nearest_center(point, centers)]


# returns the predicted moves for walking from position to cell, running the detector there and then searching like
# my bot. found is the chance the lostbot is in cell, then no moves are left. warmth from project 2 minus found is the
# chance of a ping and one minus warmth is the chance of no ping, and each one is multiplied by the prediction for
# the probabilities after that reading
def predicted_total(ship, prob, position, cell, model):
    walk = len(bfs(ship, position, cell, set())) - 1
    found = prob[cell[0]][cell[1]]
    heat = strategies.warmth(prob, cell, ALPHA)
    total = walk
    if heat - found > 1e-12:   # skips a reading that can not happen, its probabilities would be divided by zero
        total += (heat - found) * predicted_moves(ship, update_type_b(prob, cell, True, ALPHA), cell, model)
    if 1 - heat > 1e-12:
        total += (1 - heat) * predicted_moves(ship, update_type_b(prob, cell, False, ALPHA), cell, model)
    return total


# returns a list of the most likely cells, at most count of them, starting with the biggest probability
def likeliest_cells(prob, count):
    cells = []
    for row in range(len(prob)):
        for col in range(len(prob)):
            if prob[row][col] > 0:
                cells.append((prob[row][col], (row, col)))
    cells.sort(reverse=True)
    best = []
    for i in range(min(count, len(cells))):
        best.append(cells[i][1])
    return best


# runs one search like run_episode with my bot, except that the model picks the target. when every_step is false the
# model only picks at long walks and compares the choices most likely cells, when it is true it picks after every
# reading and also compares the neighbors. returns the moves, the readings, how many times the model picked, how many
# of those it changed, and the total moves of the walks my bot would have taken and of the walks the model took
def run_model_episode(ship, bot_start, lost, seed, model, every_step, choices):
    np.random.seed(seed)
    prob = open_mask(ship)
    prob = prob / prob.sum()
    position = bot_start
    moves = 0
    readings = 0
    decisions = 0
    changed = 0
    my_walks = 0
    model_walks = 0

    while moves + readings < MAX_ACTIONS:
        readings += 1
        if position == lost:
            break
        ping = type_b_ping(position, lost, ALPHA)
        prob = update_type_b(prob, position, ping, ALPHA)

        target = strategies.my_b(ship, prob, position, ALPHA)
        if every_step or target not in ship.neighbors(position):   # at a long walk my bot walks to a cell further away
            decisions += 1
            options = likeliest_cells(prob, choices)
            if every_step:
                for cell in ship.neighbors(position):
                    options.append(cell)
            best = target
            best_total = predicted_total(ship, prob, position, target, model)
            for cell in options:
                total = predicted_total(ship, prob, position, cell, model)
                if total < best_total:
                    best = cell
                    best_total = total
            if best != target:
                changed += 1
            my_walks += len(bfs(ship, position, target, set())) - 1
            model_walks += len(bfs(ship, position, best, set())) - 1
            target = best

        path = bfs(ship, position, target, set())
        moves += len(path) - 1
        position = target

    return moves, readings, decisions, changed, my_walks, model_walks


# runs my normal bot and the model bot on one ship and returns one row for bonus.csv
def run_ship(job):
    trial, model, every_step, choices = job
    ship, bot_start, lost = setup_trial(D, trial)
    states, moves, readings = run_episode(ship, bot_start, lost, "mine", SEED + trial)
    result = run_model_episode(ship, bot_start, lost, SEED + trial, model, every_step, choices)
    row = [trial, every_step, moves, readings]
    for value in result:
        row.append(value)
    return row


# runs my normal bot and the model bot on every ship in ships at the same time and returns their rows
def run_setting(pool, ships, model, every_step, choices):
    jobs = []
    for trial in ships:
        jobs.append((trial, model, every_step, choices))
    return pool.map(run_ship, jobs)


# returns one column of the summary table, the averages and the comparison of my bot and the model bot over rows
def summarize(rows):
    ships = len(rows)
    totals = [0, 0, 0, 0, 0, 0, 0, 0]   # the sum of every column after ship and every_step
    savings = []
    better = 0
    worse = 0
    for row in rows:
        for j in range(8):
            totals[j] += row[j + 2]
        savings.append(row[2] - row[4])
        if row[4] < row[2]:
            better += 1
        elif row[4] > row[2]:
            worse += 1
    average_saving = sum(savings) / ships
    squares = 0
    for saving in savings:
        squares += (saving - average_saving) ** 2
    standard_error = (squares / (ships - 1)) ** 0.5 / ships ** 0.5
    return [round(totals[0] / ships, 1), round(totals[2] / ships, 1),
            round(totals[1] / ships, 1), round(totals[3] / ships, 1),
            round((totals[0] + 0.5 * totals[1]) / ships, 1), round((totals[2] + 0.5 * totals[3]) / ships, 1),
            round(average_saving, 1), round(standard_error, 1), better, worse,
            f"{totals[5]} of {totals[4]}", round(totals[6] / totals[4], 1), round(totals[7] / totals[4], 1)]


# tunes the number of cells on ships 600 to 799, then runs the test ships with the best number at long walks and
# with the model picking every step, with both models. saves every test ship in bonus.csv, the tuning in
# bonus_tuning.csv and the summary in bonus_summary.csv in the results folder
def main():
    names = ["average moves of my bot", "average moves with the model", "average readings of my bot",
             "average readings with the model", "average cost of my bot", "average cost with the model",
             "moves saved per ship", "standard error of the moves saved", "ships where the model used fewer moves",
             "ships where the model used more moves", "times the model changed my bots target",
             "average moves of the walk my bot picked", "average moves of the walk the model picked"]
    model = build_model(CLUSTERS)
    with Pool() as pool:
        tuning = []
        best_choices = CHOICE_COUNTS[0]
        best_saving = -math.inf
        for choices in CHOICE_COUNTS:
            column = summarize(run_setting(pool, TUNE_SHIPS, model, False, choices))
            tuning.append([choices] + column)
            print(choices, column)
            if column[6] > best_saving:   # the number of cells that saves the most moves is kept
                best_choices = choices
                best_saving = column[6]
        pd.DataFrame(tuning, columns=["cells compared"] + names).to_csv("results/bonus_tuning.csv", index=False)

        long_walk_rows = run_setting(pool, TEST_SHIPS, model, False, best_choices)
        every_step_rows = run_setting(pool, TEST_SHIPS, model, True, EVERY_STEP_CHOICES)
        big_model = build_model(BIG_CLUSTERS)
        big_rows = run_setting(pool, TEST_SHIPS, big_model, True, EVERY_STEP_CHOICES)

    saved = []
    for setting, rows in [["long walks", long_walk_rows], ["every step", every_step_rows],
                          [f"every step with {BIG_CLUSTERS} clusters", big_rows]]:
        for row in rows:
            saved.append([setting] + row)
    pd.DataFrame(saved, columns=["setting", "ship", "every step", "moves", "readings", "model moves",
                                 "model readings", "model picks", "changed", "my walks", "model walks"]).to_csv(
        "results/bonus.csv", index=False)

    long_walk_column = summarize(long_walk_rows)
    every_step_column = summarize(every_step_rows)
    big_column = summarize(big_rows)
    summary = [["most likely cells compared", best_choices, EVERY_STEP_CHOICES, EVERY_STEP_CHOICES]]
    for i in range(len(names)):
        summary.append([names[i], long_walk_column[i], every_step_column[i], big_column[i]])
        print(summary[i + 1])
    pd.DataFrame(summary, columns=["", "model at long walks", "model at every step",
                                   f"model at every step with {BIG_CLUSTERS} clusters"]).to_csv(
        "results/bonus_summary.csv", index=False)


if __name__ == "__main__":
    main()
