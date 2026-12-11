import numpy as np

# this file turns one state, the probabilities and the locatorbot's position on a ship, into the numbers this project
# uses. a ruled out cell is an open cell with probability 0, a possible cell is one the lostbot could still be in


# returns the edge share, every side of a ruled out cell that touches a possible cell is counted, then the count is
# divided by the number of ruled out cells. separate crosses are mostly edge, a trail of crosses is not
def edge_share(ship, prob):
    ruled_out = 0
    edges = 0
    for row, col in ship.open_cells():
        if prob[row][col] == 0:
            ruled_out += 1
            for other_row, other_col in ship.neighbors((row, col)):
                if prob[other_row][other_col] > 0:
                    edges += 1
    return edges / ruled_out


# returns the biggest probability on the map, which says how sure the map is about where the lostbot is
def biggest_probability(prob):
    return float(prob.max())


# returns the two maps the cnn looks at as one array, the first map is 1 on every ruled out cell and the second map
# is 1 on every possible cell, everything else is 0
def two_maps(ship, prob):
    maps = np.zeros((2, ship.D, ship.D), dtype=np.uint8)
    for row, col in ship.open_cells():
        if prob[row][col] == 0:
            maps[0][row][col] = 1
        else:
            maps[1][row][col] = 1
    return maps
