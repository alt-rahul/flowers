import math
from collections import deque

from search import map_distance
from simulation import ALPHA
from strategies import warmth

# this file turns one state, the probabilities and the locatorbot's position on a ship, into a short list of numbers.
# dist is always the map from map_distance in project 1, the number of moves from the locatorbot to every cell

# the name of every number in the order state_features returns them
FEATURE_NAMES = ["islands_per_zero", "walking_distance", "spread_50", "spread_90", "biggest_prob",
                 "moves_to_likeliest", "possible_cells", "zero_cells", "zero_neighbors", "neighbor_prob",
                 "prob_within_5", "warmth"]


# returns the number of groups of touching open cells whose probability is zero, and how many zero cells there are.
# every group is found with a bfs from one zero cell that only steps onto other zero cells
def footprint_islands(ship, prob):
    zero_cells = set()
    for row, col in ship.open_cells():
        if prob[row][col] == 0:
            zero_cells.add((row, col))
    seen = set()
    islands = 0
    for cell in zero_cells:
        if cell in seen:
            continue
        islands += 1   # a zero cell no earlier group reached starts a new group
        fringe = deque([cell])
        seen.add(cell)
        while len(fringe) > 0:
            current = fringe.popleft()
            for child in ship.neighbors(current):
                if child in zero_cells and child not in seen:
                    seen.add(child)
                    fringe.append(child)
    return islands, len(zero_cells)


# returns the sum over every open cell of its probability times its number of moves from the locatorbot
def walking_distance(prob, dist):
    total = 0
    for row in range(len(prob)):
        for col in range(len(prob)):
            if dist[row][col] != math.inf:
                total += prob[row][col] * dist[row][col]
    return total


# returns how many cells it takes to add up to share of the probability, starting from the biggest probability
def spread(prob, share):
    values = []
    for row in range(len(prob)):
        for col in range(len(prob)):
            values.append(prob[row][col])
    values.sort(reverse=True)
    total = 0
    count = 0
    for value in values:
        total += value
        count += 1
        if total >= share:
            break
    return count


# returns the cell with the biggest probability and that probability, ties go to the first one found
def most_likely(prob):
    best = None
    biggest = -1
    for row in range(len(prob)):
        for col in range(len(prob)):
            if prob[row][col] > biggest:
                biggest = prob[row][col]
                best = (row, col)
    return best, biggest


# returns the list of 12 numbers for the state, in the same order as the names above
def state_features(ship, prob, position):
    dist = map_distance(ship, [position], set())
    islands, zero_cells = footprint_islands(ship, prob)
    likeliest, biggest = most_likely(prob)

    possible = 0      # cells the lostbot could still be in
    within_5 = 0      # probability of the cells at most 5 moves away
    for row in range(len(prob)):
        for col in range(len(prob)):
            if prob[row][col] > 0:
                possible += 1
            if dist[row][col] <= 5:
                within_5 += prob[row][col]

    zero_neighbors = 0
    neighbor_prob = 0
    for row, col in ship.neighbors(position):
        if prob[row][col] == 0:
            zero_neighbors += 1
        neighbor_prob += prob[row][col]

    return [islands / zero_cells,
            walking_distance(prob, dist),
            spread(prob, 0.5),
            spread(prob, 0.9),
            biggest,
            dist[likeliest[0]][likeliest[1]],
            possible,
            zero_cells,
            zero_neighbors / len(ship.neighbors(position)),
            neighbor_prob,
            within_5,
            warmth(prob, position, ALPHA)]
