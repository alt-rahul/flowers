import math

import numpy as np

# this file has the learning algorithms from class written out by hand, logistic regression with gradient descent,
# pca, k means and linear regression. numpy is only used to add and multiply whole arrays, to find eigenvectors and to
# solve the linear regression equations


# returns the average and the standard deviation of every column of X, a column that never changes gets a
# standard deviation of 1 so nothing is divided by zero
def column_stats(X):
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    for j in range(len(stds)):
        if stds[j] == 0:
            stds[j] = 1
    return means, stds


# returns a copy of X where every column has its training average taken away and is divided by its training
# standard deviation, so a column with big numbers does not count more than one with small numbers
def scale(X, means, stds):
    return (X - means) / stds


# returns the sigmoid of every number in z
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# trains logistic regression with gradient descent on the binary cross entropy loss and returns the weights and the
# bias. X has one row per state and labels is 1 for a state from my bot and 0 for one from the baseline bot.
# every step moves the weights a little bit against the gradient of the loss
def train_logistic(X, labels, steps, step_size):
    weights = np.zeros(X.shape[1])
    bias = 0.0
    for step in range(steps):
        errors = sigmoid(X @ weights + bias) - labels   # predicted chance minus the real label for every row
        weights = weights - step_size * (X.T @ errors) / len(labels)
        bias = bias - step_size * errors.sum() / len(labels)
    return weights, bias


# returns a list with a 1 for every row of X where the chance of my bot is at least one half and a 0 otherwise
def predict_logistic(X, weights, bias):
    chances = sigmoid(X @ weights + bias)
    guesses = []
    for chance in chances:
        if chance >= 0.5:
            guesses.append(1)
        else:
            guesses.append(0)
    return guesses


# returns an array with the count eigenvectors of X transpose X that have the biggest eigenvalues as its rows,
# these are the directions the rows of X spread out the most in. X should already be scaled
def pca_directions(X, count):
    values, vectors = np.linalg.eigh(X.T @ X)   # the eigenvalues come back from smallest to biggest
    columns = vectors.T                         # so the eigenvectors are rows instead of columns
    directions = []
    for i in range(count):
        directions.append(columns[len(values) - 1 - i])
    return np.array(directions)


# returns the squared distance between two points with the same amount of numbers
def squared_distance(first, second):
    total = 0
    for d in range(len(first)):
        total += (first[d] - second[d]) ** 2
    return total


# returns the index of the center in centers that is closest to point
def nearest_center(point, centers):
    best = 0
    best_distance = math.inf
    for j in range(len(centers)):
        distance = squared_distance(point, centers[j])
        if distance < best_distance:
            best = j
            best_distance = distance
    return best


# runs k means on points, a list of points with the same amount of numbers, with the given number of clusters and
# returns the centers and the cluster of every point. it starts with random points as the centers, then repeats two
# steps until no point changes its cluster:
# 1. puts every point in the cluster of its closest center
# 2. moves every center to the average of the points in its cluster
def k_means(points, clusters, seed):
    np.random.seed(seed)
    order = list(range(len(points)))
    np.random.shuffle(order)
    centers = []
    for j in range(clusters):
        centers.append(list(points[order[j]]))
    labels = [-1] * len(points)
    size = len(points[0])   # how many numbers every point has

    for rounds in range(300):
        changed = False
        for i in range(len(points)):
            closest = nearest_center(points[i], centers)
            if closest != labels[i]:
                labels[i] = closest
                changed = True
        if not changed:
            break
        sums = []     # the sum of every number of the points in each cluster
        counts = []   # how many points are in each cluster
        for j in range(clusters):
            sums.append([0] * size)
            counts.append(0)
        for i in range(len(points)):
            for d in range(size):
                sums[labels[i]][d] += points[i][d]
            counts[labels[i]] += 1
        for j in range(clusters):
            if counts[j] > 0:   # a center with no points stays where it is
                center = []
                for d in range(size):
                    center.append(sums[j][d] / counts[j])
                centers[j] = center
    return centers, labels


# returns the average distance from every point to the center of its cluster, this is what the elbow plot shows
def average_distance(points, centers, labels):
    total = 0
    for i in range(len(points)):
        total += math.sqrt(squared_distance(points[i], centers[labels[i]]))
    return total / len(points)


# returns the average of values over the points in every cluster, a cluster with no points gets the overall average
def cluster_averages(labels, values, clusters):
    sums = [0] * clusters
    counts = [0] * clusters
    for i in range(len(labels)):
        sums[labels[i]] += values[i]
        counts[labels[i]] += 1
    overall = sum(values) / len(values)
    averages = []
    for j in range(clusters):
        if counts[j] > 0:
            averages.append(sums[j] / counts[j])
        else:
            averages.append(overall)
    return averages


# returns the predicted moves left for every point, which is the average of the cluster whose center is closest
def predict_clusters(points, centers, averages):
    predictions = []
    for point in points:
        predictions.append(averages[nearest_center(point, centers)])
    return predictions


# returns the weights of linear regression, one for every number of a point and the constant last. these give the
# straight line formula with the smallest squared error, found by solving the least squares equations from the intro
# to supervised learning lecture, inputs transpose inputs times the weights equals inputs transpose values
def train_linear(points, values):
    rows = []
    for point in points:
        rows.append(list(point) + [1])   # the 1 at the end is multiplied by the constant
    inputs = np.array(rows, dtype=float)
    return np.linalg.solve(inputs.T @ inputs, inputs.T @ np.array(values, dtype=float))


# returns the linear regression prediction for every point
def predict_linear(points, weights):
    predictions = []
    for point in points:
        total = weights[len(weights) - 1]
        for j in range(len(point)):
            total += weights[j] * point[j]
        predictions.append(total)
    return predictions


# returns the mean absolute error, the average gap between the predictions and the real values
def mean_absolute_error(predictions, values):
    total = 0
    for i in range(len(values)):
        total += abs(predictions[i] - values[i])
    return total / len(values)
