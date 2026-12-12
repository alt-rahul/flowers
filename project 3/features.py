import numpy as np

# this file has the functions that take the ship and the probability array of one state and return the numbers and
# maps saved for that state


# takes the ship and the probability array counts every side of an open cell with probability 0 that touches a cell with
# probability above 0 and returns that count divided by the number of open cells with probability 0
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


# takes the probability array and returns its largest value as a float
def biggest_probability(prob):
    return float(prob.max())


# takes the ship and the probability array and returns an array of two maps the size of the ship where the first map is
# 1 on every open cell with probability 0 and the second map is 1 on every open cell with probability above 0. also
# every other cell is 0
def two_maps(ship, prob):
    maps = np.zeros((2, ship.D, ship.D), dtype=np.uint8)
    for row, col in ship.open_cells():
        if prob[row][col] == 0:
            maps[0][row][col] = 1
        else:
            maps[1][row][col] = 1
    return maps
