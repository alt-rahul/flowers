import numpy as np
import pandas as pd

from features import FEATURE_NAMES
from generate import MAP_EVERY
from models import column_stats, pca_directions, predict_logistic, scale, train_logistic

# this file answers question 1, it compares the searches of the two bots and trains logistic regression to tell
# which bot a single state came from. ships 0 to 799 are for training and ships 800 to 999 are only for testing

TRAIN_SHIPS = 800
STEPS = 2000       # gradient descent steps for logistic regression
STEP_SIZE = 0.5
WINDOW = 5         # the window around the locatorbot goes 5 cells each way, so it is 11 by 11
READING_GROUPS = [["1 to 2", 1, 2], ["3 to 5", 3, 5], ["6 to 10", 6, 10], ["11 to 20", 11, 20],
                  ["21 to 40", 21, 40], ["41 or more", 41, 100000]]
FIRST_FEATURE = 7  # the column of states.csv where the 12 numbers start


# returns the 12 numbers of one row of states.csv as a list
def feature_numbers(row):
    numbers = []
    for j in range(FIRST_FEATURE, len(row)):
        numbers.append(row[j])
    return numbers


# returns the median of a list of numbers
def median(values):
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2 == 1:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


# returns a table with one row for each bot, the average and median moves, the average readings and the average
# moves between two readings, plus the number of ships where my bot used fewer moves than the baseline
def episode_table(episodes):
    table = []
    for bot in ["baseline", "mine"]:
        moves = []
        readings = []
        for ship, name, ship_moves, ship_readings in episodes:
            if name == bot:
                moves.append(ship_moves)
                readings.append(ship_readings)
        table.append([bot, round(sum(moves) / len(moves), 1), median(moves), round(sum(readings) / len(readings), 1),
                      round(sum(moves) / sum(readings), 1)])
    fewer = 0
    ships = 0
    for i in range(0, len(episodes), 2):   # every ship has the baseline row and then my row
        ships += 1
        if episodes[i + 1][2] < episodes[i][2]:
            fewer += 1
    table.append(["mine used fewer moves", f"{fewer} of {ships} ships", "", "", ""])
    return pd.DataFrame(table, columns=["bot", "average moves", "median moves", "average readings",
                                        "moves per reading"])


# returns the accuracy on the baseline states, on my states and the average of the two, guesses and labels are lists
# of 0 and 1. the average of the two is used because there are more of my states, so always guessing mine would
# already get most of them right
def accuracies(guesses, labels):
    right = [0, 0]
    total = [0, 0]
    for i in range(len(labels)):
        total[labels[i]] += 1
        if guesses[i] == labels[i]:
            right[labels[i]] += 1
    baseline = right[0] / total[0]
    mine = right[1] / total[1]
    return [round(100 * baseline, 1), round(100 * mine, 1), round(100 * (baseline + mine) / 2, 1)]


# trains logistic regression on the training rows of X and returns the three accuracies on the test rows and the
# weights. X is an array with one row per state, labels is 1 for mine and 0 for the baseline
def train_and_test(X, labels, is_train):
    train_rows = []
    test_rows = []
    for i in range(len(labels)):
        if is_train[i]:
            train_rows.append(i)
        else:
            test_rows.append(i)
    X_train = np.array([X[i] for i in train_rows])
    X_test = np.array([X[i] for i in test_rows])
    means, stds = column_stats(X_train)
    X_train = scale(X_train, means, stds)
    X_test = scale(X_test, means, stds)
    train_labels = np.array([labels[i] for i in train_rows])
    test_labels = [labels[i] for i in test_rows]
    weights, bias = train_logistic(X_train, train_labels, STEPS, STEP_SIZE)
    guesses = predict_logistic(X_test, weights, bias)
    return accuracies(guesses, test_labels), weights, guesses, test_rows


# returns the 11 by 11 square of probabilities around position as one list, cells off the ship count as 0
def window(prob, position):
    values = []
    for row in range(position[0] - WINDOW, position[0] + WINDOW + 1):
        for col in range(position[1] - WINDOW, position[1] + WINDOW + 1):
            if 0 <= row < len(prob) and 0 <= col < len(prob):
                values.append(prob[row][col])
            else:
                values.append(0)
    return values


# returns a table with the accuracy of every way of describing a state, using only the ships whose whole
# probability arrays were saved, so every row of the table is trained and tested on the same states
def compare_inputs(states, maps):
    rows = []
    for row in states:
        if row[0] % MAP_EVERY == 0:
            rows.append(row)
    labels = []
    is_train = []
    islands = []
    summary = []
    both = []
    windows = []
    whole = []
    for i in range(len(rows)):
        labels.append(1 if rows[i][1] == "mine" else 0)
        is_train.append(rows[i][0] < TRAIN_SHIPS)
        numbers = feature_numbers(rows[i])
        islands.append([numbers[0]])
        rest = []   # every number except the islands
        for j in range(1, len(numbers)):
            rest.append(numbers[j])
        summary.append(rest)
        both.append(numbers)
        windows.append(window(maps[i], (rows[i][2], rows[i][3])))
        whole.append(maps[i].flatten())   # flatten turns the 50 by 50 array into one list of 2500 numbers

    table = []
    for name, X in [("footprint islands (1 number)", islands), ("summary (11 numbers)", summary),
                    ("islands + summary (12 numbers)", both), ("11 by 11 window (121 numbers)", windows),
                    ("whole map (2500 numbers)", whole)]:
        result = train_and_test(np.array(X), labels, is_train)[0]
        table.append([name] + result)
        print(name, result)

    # pca, the directions come from the training states only, then every state becomes its first few coordinates
    whole = np.array(whole, dtype=float)
    train_whole = []
    for i in range(len(rows)):
        if is_train[i]:
            train_whole.append(whole[i])
    means, stds = column_stats(np.array(train_whole))
    for count in [20, 2]:
        directions = pca_directions(scale(np.array(train_whole), means, stds), count)
        coordinates = scale(whole, means, stds) @ directions.T   # the coordinate of every state along every direction
        result = train_and_test(coordinates, labels, is_train)[0]
        table.append([f"pca of the whole map ({count} numbers)"] + result)
        print(count, result)
    return pd.DataFrame(table, columns=["inputs", "baseline states right %", "my states right %", "average %"])


# returns a table with the accuracy on each bots test states, split up by how many readings were done so far
def accuracy_by_readings(states, guesses, test_rows):
    table = []
    for name, low, high in READING_GROUPS:
        right = [0, 0]
        total = [0, 0]
        for i in range(len(test_rows)):
            row = states[test_rows[i]]
            if low <= row[5] <= high:
                label = 1 if row[1] == "mine" else 0
                total[label] += 1
                if guesses[i] == label:
                    right[label] += 1
        table.append([name, round(100 * right[0] / total[0], 1), round(100 * right[1] / total[1], 1), total[0], total[1]])
    return pd.DataFrame(table, columns=["readings so far", "baseline states right %", "my states right %",
                                        "baseline states", "my states"])


# runs every part of question 1 and saves the tables in the results folder
def main():
    episodes = pd.read_csv("results/episodes.csv").values.tolist()
    episode_table(episodes).to_csv("results/q1_episodes.csv", index=False)

    # the main model, logistic regression on the 12 numbers of every state from all 1000 ships
    states = pd.read_csv("results/states.csv").values.tolist()
    X = []
    labels = []
    is_train = []
    for row in states:
        X.append(feature_numbers(row))
        labels.append(1 if row[1] == "mine" else 0)
        is_train.append(row[0] < TRAIN_SHIPS)
    result, weights, guesses, test_rows = train_and_test(np.array(X), labels, is_train)
    print("main model", result)
    pd.DataFrame([result], columns=["baseline states right %", "my states right %", "average %"]).to_csv(
        "results/q1_main.csv", index=False)
    weight_table = []
    for j in range(len(FEATURE_NAMES)):
        weight_table.append([FEATURE_NAMES[j], round(weights[j], 3)])
    pd.DataFrame(weight_table, columns=["input", "weight"]).to_csv("results/q1_weights.csv", index=False)
    accuracy_by_readings(states, guesses, test_rows).to_csv("results/q1_by_readings.csv", index=False)

    # the comparison of different inputs on the ships with saved probability arrays
    maps = np.load("data/maps.npy")
    compare_inputs(states, maps).to_csv("results/q1_compare.csv", index=False)


if __name__ == "__main__":
    main()
