from multiprocessing import Pool

import numpy as np
import pandas as pd

from models import (average_distance, cluster_averages, k_means, mean_absolute_error, nearest_center,
                    predict_clusters, predict_linear, train_linear)

# this file answers question 2, it predicts how many moves my bot still needs from a state. every state is turned
# into two numbers, the walking distance and the spread, and k means puts the training states into clusters. the
# prediction for a state is the average moves left of the training states in the cluster with the closest center.
# it also tries other inputs and linear regression, to compare them with this model

TRAIN_SHIPS = 800
CLUSTER_COUNTS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 50]   # the number of clusters tried for the elbow plot
CLUSTERS = 4   # the number of clusters picked from the elbow plot
KMEANS_SEED = 0
SUMMARY_NAMES = ["walking_distance", "spread_50", "spread_90", "biggest_prob", "moves_to_likeliest", "possible_cells",
                 "zero_cells", "zero_neighbors", "neighbor_prob", "prob_within_5", "warmth"]
MODEL_INPUTS = ["walking_distance", "spread_90"]   # the two numbers the model uses
INPUT_CHOICES = [["walking distance", ["walking_distance"]], ["walking distance and spread 90", MODEL_INPUTS],
                 ["all 11 summary numbers", SUMMARY_NAMES]]   # the inputs compared in the alternatives table


# returns the correlation of two lists of numbers, 1 means they go up together along a straight line, 0 means there
# is no straight line between them and minus 1 means one goes down when the other goes up
def correlation(first, second):
    first_mean = sum(first) / len(first)
    second_mean = sum(second) / len(second)
    together = 0
    first_squares = 0
    second_squares = 0
    for i in range(len(first)):
        together += (first[i] - first_mean) * (second[i] - second_mean)
        first_squares += (first[i] - first_mean) ** 2
        second_squares += (second[i] - second_mean) ** 2
    return together / (first_squares * second_squares) ** 0.5


# returns a table with the correlation between every summary number and the moves left, over my training states
def correlation_table():
    table = pd.read_csv("results/states.csv")
    ships = list(table["ship"])
    bots = list(table["bot"])
    moves_left = list(table["moves_left"])
    rows = []
    for i in range(len(bots)):
        if bots[i] == "mine" and ships[i] < TRAIN_SHIPS:
            rows.append(i)
    moves = []
    for i in rows:
        moves.append(moves_left[i])
    result = []
    for name in SUMMARY_NAMES:
        column = list(table[name])
        values = []
        for i in rows:
            values.append(column[i])
        result.append([name, round(correlation(values, moves), 3)])
    return pd.DataFrame(result, columns=["input", "correlation with moves left"])


# returns four lists from the states of my bot, the numbers in columns of every training state, their moves left,
# and the same for the test states
def load_states(columns=MODEL_INPUTS):
    table = pd.read_csv("results/states.csv")
    values = []   # every column as a list
    for name in columns:
        values.append(list(table[name]))
    moves_left = list(table["moves_left"])
    ships = list(table["ship"])
    bots = list(table["bot"])
    train_points = []
    train_moves = []
    test_points = []
    test_moves = []
    for i in range(len(bots)):
        if bots[i] != "mine":
            continue
        point = []
        for column in values:
            point.append(column[i])
        if ships[i] < TRAIN_SHIPS:
            train_points.append(point)
            train_moves.append(moves_left[i])
        else:
            test_points.append(point)
            test_moves.append(moves_left[i])
    return train_points, train_moves, test_points, test_moves


# returns the average and standard deviation of every number over the training points
def point_stats(points):
    means = []
    stds = []
    for j in range(len(points[0])):
        total = 0
        for point in points:
            total += point[j]
        mean = total / len(points)
        squares = 0
        for point in points:
            squares += (point[j] - mean) ** 2
        means.append(mean)
        stds.append((squares / len(points)) ** 0.5)
    return means, stds


# returns new points where each number has its training average taken away and is divided by its training standard
# deviation, so the walking distance and the spread count the same in the distance to a center
def scale_points(points, means, stds):
    scaled = []
    for point in points:
        numbers = []
        for j in range(len(point)):
            numbers.append((point[j] - means[j]) / stds[j])
        scaled.append(numbers)
    return scaled


# runs k means with one number of clusters and returns that number, the average distance to the centers, the train
# error and the test error. job has the number of clusters, the scaled train points and moves and the scaled test
# points and moves
def try_clusters(job):
    clusters, train_points, train_moves, test_points, test_moves = job
    centers, labels = k_means(train_points, clusters, KMEANS_SEED)
    averages = cluster_averages(labels, train_moves, clusters)
    train_error = mean_absolute_error(predict_clusters(train_points, centers, averages), train_moves)
    test_error = mean_absolute_error(predict_clusters(test_points, centers, averages), test_moves)
    return [clusters, round(average_distance(train_points, centers, labels), 4), round(train_error, 1),
            round(test_error, 1)]


# returns one row of the alternatives table for one choice of inputs, the train and test error of k means with the
# picked number of clusters and of linear regression. job has the name of the inputs and their columns
def try_inputs(job):
    name, columns = job
    train_points, train_moves, test_points, test_moves = load_states(columns)
    means, stds = point_stats(train_points)
    scaled_train = scale_points(train_points, means, stds)
    scaled_test = scale_points(test_points, means, stds)
    centers, labels = k_means(scaled_train, CLUSTERS, KMEANS_SEED)
    averages = cluster_averages(labels, train_moves, CLUSTERS)
    weights = train_linear(train_points, train_moves)
    row = [name, len(columns)]
    row.append(round(mean_absolute_error(predict_clusters(scaled_train, centers, averages), train_moves), 1))
    row.append(round(mean_absolute_error(predict_clusters(scaled_test, centers, averages), test_moves), 1))
    row.append(round(mean_absolute_error(predict_linear(train_points, weights), train_moves), 1))
    row.append(round(mean_absolute_error(predict_linear(test_points, weights), test_moves), 1))
    print(row)
    return row


# returns the errors of the two simple guesses everything is compared to, a random moves left from the training
# states and the average moves left of the training states
def simple_guesses(train_moves, test_moves):
    np.random.seed(0)
    random_guesses = []
    for i in range(len(test_moves)):
        random_guesses.append(train_moves[np.random.randint(len(train_moves))])
    average = sum(train_moves) / len(train_moves)
    average_guesses = [average] * len(test_moves)
    return mean_absolute_error(random_guesses, test_moves), mean_absolute_error(average_guesses, test_moves)


# runs every part of question 2 and saves the tables in the results folder
def main():
    correlation_table().to_csv("results/q2_correlations.csv", index=False)
    train_points, train_moves, test_points, test_moves = load_states()
    means, stds = point_stats(train_points)
    scaled_train = scale_points(train_points, means, stds)
    scaled_test = scale_points(test_points, means, stds)
    print(len(train_points), "training states and", len(test_points), "test states")

    # the elbow plot, k means with every number of clusters, run on every core at once
    jobs = []
    for clusters in CLUSTER_COUNTS:
        jobs.append((clusters, scaled_train, train_moves, scaled_test, test_moves))
    with Pool() as pool:
        elbow = pool.map(try_clusters, jobs)
    pd.DataFrame(elbow, columns=["clusters", "average distance to center", "train error", "test error"]).to_csv(
        "results/q2_elbow.csv", index=False)

    # the final model with the number of clusters picked from the elbow plot
    centers, labels = k_means(scaled_train, CLUSTERS, KMEANS_SEED)
    averages = cluster_averages(labels, train_moves, CLUSTERS)
    train_predictions = predict_clusters(scaled_train, centers, averages)
    test_predictions = predict_clusters(scaled_test, centers, averages)
    random_error, average_error = simple_guesses(train_moves, test_moves)
    errors = [["random guess", round(random_error, 1)],
              ["average of the training states", round(average_error, 1)],
              ["k means clusters on the training states", round(mean_absolute_error(train_predictions, train_moves), 1)],
              ["k means clusters on the test states", round(mean_absolute_error(test_predictions, test_moves), 1)]]
    pd.DataFrame(errors, columns=["prediction", "mean absolute error"]).to_csv("results/q2_errors.csv", index=False)
    print(errors)

    # every cluster with its center in the original numbers, its prediction and the real average on the test states
    test_labels = []
    for point in scaled_test:
        test_labels.append(nearest_center(point, centers))
    pairs = []   # the prediction of every cluster and its row, so the rows can be sorted by the prediction
    for j in range(CLUSTERS):
        train_count = 0
        for label in labels:
            if label == j:
                train_count += 1
        test_count = 0
        test_total = 0
        for i in range(len(test_labels)):
            if test_labels[i] == j:
                test_count += 1
                test_total += test_moves[i]
        test_average = ""
        if test_count > 0:
            test_average = round(test_total / test_count, 1)
        row = [j, round(centers[j][0] * stds[0] + means[0], 2), round(centers[j][1] * stds[1] + means[1], 1),
               train_count, round(averages[j], 1), test_count, test_average]
        pairs.append((averages[j], row))
    pairs.sort()   # from the smallest prediction to the biggest
    table = []
    for prediction, row in pairs:
        row[0] = len(table) + 1   # the clusters are numbered from the smallest prediction to the biggest
        table.append(row)
    pd.DataFrame(table, columns=["cluster", "walking distance", "spread 90", "train states", "prediction",
                                 "test states", "test average"]).to_csv("results/q2_clusters.csv", index=False)
    pd.DataFrame([["walking_distance", means[0], stds[0]], ["spread_90", means[1], stds[1]]],
                 columns=["input", "mean", "std"]).to_csv("results/q2_scale.csv", index=False)

    # the same model with other inputs, next to linear regression with each of them
    jobs = []
    for name, columns in INPUT_CHOICES:
        jobs.append((name, columns))
    with Pool() as pool:
        alternatives = pool.map(try_inputs, jobs)
    weights = train_linear(train_points, train_moves)
    pd.DataFrame(alternatives, columns=["inputs", "numbers", "k means train error", "k means test error",
                                        "linear regression train error", "linear regression test error"]).to_csv(
        "results/q2_alternatives.csv", index=False)
    pd.DataFrame([["walking_distance", weights[0]], ["spread_90", weights[1]], ["constant", weights[2]]],
                 columns=["input", "weight"]).to_csv("results/q2_linear.csv", index=False)


if __name__ == "__main__":
    main()
