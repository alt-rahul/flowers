import math
import random

import pandas as pd
import torch

# this file reads the states file and saves the question 2 tables in the results folder. the number of groups of the
# lookup table is picked with ships 0 to 599 for fitting and ships 600 to 799 for checking. ships 800 to 999 are only
# used for testing

TRAIN_SHIPS = 800
CHECK_SHIPS = 600
GROUP_COUNTS = [2, 5, 10, 20, 50, 100, 200]   # the numbers of groups tried
STEEPNESS = 20          # the starting weight of every sigmoid of the network
FINE_TUNE_STEPS = 300   # training steps for the network made from the table
FINE_TUNE_SIZE = 0.01
RANDOM_STEPS = 3000     # training steps for the same network from a random start
RANDOM_SIZE = 0.05
CURVE_POINTS = 200      # points of the table and the network saved for the plot


# takes the rows of the states file and two ship numbers. returns two lists with the biggest probability and the moves
# left of every state of my bot. it only uses the ships from first up to but not including last
def my_states(states, first, last):
    values = []
    lefts = []
    for row in states:
        if row[1] == "mine" and row[0] >= first and row[0] < last:
            values.append(row[8])
            lefts.append(row[6])
    return values, lefts


# takes the biggest probabilities and the moves left. also takes a number of groups. sorts the states by biggest
# probability and cuts them into groups of the same size. returns the biggest value in every group and the average moves
# left of every group
def fit_table(values, lefts, groups):
    pairs = []
    for i in range(len(values)):
        pairs.append([values[i], lefts[i]])
    pairs.sort()
    size = len(pairs) / groups
    tops = []
    averages = []
    for group in range(groups):
        total = 0
        count = 0
        for i in range(int(group * size), int((group + 1) * size)):
            total += pairs[i][1]
            count += 1
        tops.append(pairs[int((group + 1) * size) - 1][0])
        averages.append(total / count)
    return tops, averages


# takes the biggest value of every group and one value. returns the first group whose biggest value is at least the
# value or the last group
def table_group(tops, value):
    for group in range(len(tops)):
        if value <= tops[group]:
            return group
    return len(tops) - 1


# takes the lookup table and a list of values. returns a list with the average of the group of every value
def predict_table(tops, averages, values):
    predictions = []
    for value in values:
        predictions.append(averages[table_group(tops, value)])
    return predictions


# takes a list of predictions and a list of real moves left. returns the average absolute gap between them
def mean_absolute_error(predictions, lefts):
    total = 0
    for i in range(len(lefts)):
        total += abs(predictions[i] - lefts[i])
    return total / len(lefts)


# takes the lookup table and makes a network with one hidden layer of sigmoids. it has one sigmoid for every step
# between two groups. sets its weights by hand so it gives the table on the log of the biggest probability. returns the
# network
def table_network(tops, averages):
    steps = len(averages) - 1
    hidden = torch.nn.Linear(1, steps)
    output = torch.nn.Linear(steps, 1)
    with torch.no_grad():
        for j in range(steps):
            hidden.weight[j][0] = STEEPNESS
            hidden.bias[j] = -STEEPNESS * math.log(tops[j])     # the step is at the top of group j
            output.weight[0][j] = averages[j + 1] - averages[j]  # the jump from group j to the next group
        output.bias[0] = averages[0]
    return torch.nn.Sequential(hidden, torch.nn.Sigmoid(), output)


# takes a list of values. returns a tensor with one row for every value holding the log of the value
def network_inputs(values):
    rows = []
    for value in values:
        rows.append([math.log(value)])
    return torch.tensor(rows, dtype=torch.float32)


# takes a network and the training values with their moves left. also takes a number of steps and a step size. trains
# the network with Adam on the mean squared error over all the training states at once and returns nothing
def train_network(network, values, lefts, steps, step_size):
    inputs = network_inputs(values)
    targets = torch.tensor(lefts, dtype=torch.float32)
    optimizer = torch.optim.Adam(network.parameters(), lr=step_size)
    for step in range(steps):
        optimizer.zero_grad()
        loss = ((network(inputs).squeeze(1) - targets) ** 2).mean()
        loss.backward()
        optimizer.step()


# takes a network and a list of values. returns a list with the prediction of the network for every value
def predict_network(network, values):
    with torch.no_grad():
        predictions = network(network_inputs(values)).squeeze(1).tolist()
    return predictions


# takes a name and the predictions for the train and test states. also takes their real moves left. returns a row with
# the name and the train error. also the test error
def error_row(name, train_predictions, train_lefts, test_predictions, test_lefts):
    return [name, round(mean_absolute_error(train_predictions, train_lefts), 1),
            round(mean_absolute_error(test_predictions, test_lefts), 1)]


# reads the states file and runs every part of question 2. saves the q2 tuning file and the q2 errors file in the
# results folder. also saves the q2 table file and the q2 curve file
def main():
    states = pd.read_csv("results/states.csv").values.tolist()
    fit_values, fit_lefts = my_states(states, 0, CHECK_SHIPS)
    check_values, check_lefts = my_states(states, CHECK_SHIPS, TRAIN_SHIPS)
    train_values, train_lefts = my_states(states, 0, TRAIN_SHIPS)
    test_values, test_lefts = my_states(states, TRAIN_SHIPS, 1000)

    # picking the number of groups
    tuning = []
    best = None
    best_error = math.inf
    for groups in GROUP_COUNTS:
        tops, averages = fit_table(fit_values, fit_lefts, groups)
        error = mean_absolute_error(predict_table(tops, averages, check_values), check_lefts)
        tuning.append([groups, round(error, 1)])
        if error < best_error:
            best = groups
            best_error = error
    pd.DataFrame(tuning, columns=["groups", "error on ships 600 to 799"]).to_csv("results/q2_tuning.csv", index=False)

    # the two simple guesses. one is the moves left of a random training state and the other is the average of the
    # training states
    random.seed(0)
    train_average = sum(train_lefts) / len(train_lefts)
    guesses = {"random": [[], []], "average": [[], []]}
    both_lefts = [train_lefts, test_lefts]   # part 0 is the training states and part 1 is the test states
    for part in range(2):
        for left in both_lefts[part]:
            guesses["random"][part].append(random.choice(train_lefts))
            guesses["average"][part].append(train_average)
    errors = [error_row("random guess", guesses["random"][0], train_lefts, guesses["random"][1], test_lefts),
              error_row("average of the training states", guesses["average"][0], train_lefts,
                        guesses["average"][1], test_lefts)]

    # the lookup table on all the training ships
    tops, averages = fit_table(train_values, train_lefts, best)
    errors.append(error_row(f"lookup table with {best} groups", predict_table(tops, averages, train_values),
                            train_lefts, predict_table(tops, averages, test_values), test_lefts))

    # the network made from the table before and after training
    network = table_network(tops, averages)
    errors.append(error_row("network made from the table, no training", predict_network(network, train_values),
                            train_lefts, predict_network(network, test_values), test_lefts))
    train_network(network, train_values, train_lefts, FINE_TUNE_STEPS, FINE_TUNE_SIZE)
    errors.append(error_row(f"network made from the table, after {FINE_TUNE_STEPS} steps",
                            predict_network(network, train_values), train_lefts,
                            predict_network(network, test_values), test_lefts))

    # the same network from a random start
    torch.manual_seed(0)
    random_network = torch.nn.Sequential(torch.nn.Linear(1, best - 1), torch.nn.Sigmoid(), torch.nn.Linear(best - 1, 1))
    train_network(random_network, train_values, train_lefts, RANDOM_STEPS, RANDOM_SIZE)
    errors.append(error_row(f"same network from a random start, after {RANDOM_STEPS} steps",
                            predict_network(random_network, train_values), train_lefts,
                            predict_network(random_network, test_values), test_lefts))
    pd.DataFrame(errors, columns=["prediction", "train error", "test error"]).to_csv("results/q2_errors.csv",
                                                                                    index=False)

    # every group with its range and its prediction. also the real average of the test states in it
    train_counts = []
    test_totals = []
    test_counts = []
    for group in range(best):
        train_counts.append(0)
        test_totals.append(0)
        test_counts.append(0)
    for value in train_values:
        train_counts[table_group(tops, value)] += 1
    for i in range(len(test_values)):
        group = table_group(tops, test_values[i])
        test_totals[group] += test_lefts[i]
        test_counts[group] += 1
    table = []
    lower = min(train_values)
    for group in range(best):
        test_average = None
        if test_counts[group] > 0:
            test_average = round(test_totals[group] / test_counts[group], 1)
        table.append([group + 1, lower, tops[group], train_counts[group], round(averages[group], 1), test_counts[group],
                      test_average])
        lower = tops[group]
    pd.DataFrame(table, columns=["group", "lowest biggest prob", "highest biggest prob", "train states", "prediction",
                                 "test states", "test average"]).to_csv("results/q2_table.csv", index=False)

    # the table and the trained network at evenly spread points on a log scale for the plot
    curve = []
    lower = math.log(min(train_values))
    upper = math.log(max(train_values))
    points = []
    for i in range(CURVE_POINTS):
        points.append(math.exp(lower + (upper - lower) * i / (CURVE_POINTS - 1)))
    table_values = predict_table(tops, averages, points)
    network_values = predict_network(network, points)
    for i in range(CURVE_POINTS):
        curve.append([points[i], round(table_values[i], 2), round(network_values[i], 2)])
    pd.DataFrame(curve, columns=["biggest prob", "table", "network"]).to_csv("results/q2_curve.csv", index=False)
    print(pd.DataFrame(tuning))
    print(pd.DataFrame(errors))


if __name__ == "__main__":
    main()
