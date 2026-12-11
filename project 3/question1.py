import random

import numpy as np
import pandas as pd
import torch

from generate import MAP_EVERY

# this file answers question 1. it estimates how often each bot makes a long walk, averages the footprints around the
# locatorbot, picks one cutoff on the edge share and checks if a small cnn can learn the edge share by itself.
# ships 0 to 799 are for training and ships 800 to 999 are only for testing. the cnn trains on ships 0 to 599 and the
# best random start is picked on ships 600 to 799, so the test ships are never used to pick anything

TRAIN_SHIPS = 800
CHECK_SHIPS = 600   # the cnn trains on ships below this and ships from here to 799 pick the best start
WINDOW = 5          # the picture goes 5 cells each way from the locatorbot, so it is 11 by 11
FILTERS = 2         # the edge share needs exactly two filters, one for the edges and one for the ruled out cells
STARTS = 5          # random starts for the cnn
EPOCHS = 30         # every training state is used about this many times
BATCH = 500
STEP_SIZE = 0.05
SHARPNESS = 1000    # makes the sigmoid of the hand built cnn almost a cutoff


# returns one row for each bot with its average moves and readings per search, the number of ships where it used
# fewer moves than the other bot, its average edge share, and the chance of a long walk. every state except the last
# one of a search is a decision, and it is a long walk when the next state is not next to it. the chance is long walks
# divided by decisions, the maximum likelihood estimate from the intro to ml lecture
def episode_table(states, episodes):
    totals = {"baseline": [0, 0, 0], "mine": [0, 0, 0]}   # moves, readings and ships with fewer moves
    for i in range(0, len(episodes), 2):   # every ship has the baseline row and then my row
        baseline = episodes[i]
        mine = episodes[i + 1]
        totals["baseline"][0] += baseline[2]
        totals["baseline"][1] += baseline[3]
        totals["mine"][0] += mine[2]
        totals["mine"][1] += mine[3]
        if baseline[2] < mine[2]:
            totals["baseline"][2] += 1
        if mine[2] < baseline[2]:
            totals["mine"][2] += 1
    searches = len(episodes) // 2
    table = []
    for bot in ["baseline", "mine"]:
        shares = 0
        count = 0
        decisions = 0
        long_walks = 0
        for i in range(len(states)):
            row = states[i]
            if row[1] != bot:
                continue
            shares += row[7]
            count += 1
            if i + 1 < len(states) and states[i + 1][0] == row[0] and states[i + 1][1] == bot:
                decisions += 1
                if abs(states[i + 1][2] - row[2]) + abs(states[i + 1][3] - row[3]) > 1:
                    long_walks += 1
        table.append([bot, round(totals[bot][0] / searches, 1), round(totals[bot][1] / searches, 1), totals[bot][2],
                      round(shares / count, 3), decisions, long_walks, round(long_walks / decisions, 3)])
    return table


# returns the average footprint picture of each bot, for every cell of the 11 by 11 window around the locatorbot the
# share of training states where that cell is ruled out. cells off the ship count as not ruled out
def footprint_pictures(states, maps):
    size = 2 * WINDOW + 1
    totals = {"baseline": np.zeros((size, size)), "mine": np.zeros((size, size))}
    counts = {"baseline": 0, "mine": 0}
    saved = 0   # the index of the next saved pair of maps
    for row in states:
        if row[0] % MAP_EVERY != 0:
            continue
        if row[0] < TRAIN_SHIPS:
            ruled_out = maps[saved][0]
            counts[row[1]] += 1
            for i in range(size):
                for j in range(size):
                    map_row = row[2] + i - WINDOW
                    map_col = row[3] + j - WINDOW
                    if 0 <= map_row < len(ruled_out) and 0 <= map_col < len(ruled_out):
                        totals[row[1]][i][j] += ruled_out[map_row][map_col]
        saved += 1
    table = []
    for bot in ["baseline", "mine"]:
        for i in range(size):
            for j in range(size):
                table.append([bot, i - WINDOW, j - WINDOW, round(totals[bot][i][j] / counts[bot], 4)])
    return table


# returns the accuracy on the baseline states, on my states and the average of the two, guesses and labels are lists
# of 0 and 1 where 1 means my bot. the average is used because there are more of my states, so always guessing mine
# would already get most of them right
def accuracy(guesses, labels):
    right = [0, 0]
    total = [0, 0]
    for i in range(len(labels)):
        total[labels[i]] += 1
        if guesses[i] == labels[i]:
            right[labels[i]] += 1
    baseline = 100 * right[0] / total[0]
    mine = 100 * right[1] / total[1]
    return [round(baseline, 1), round(mine, 1), round((baseline + mine) / 2, 1)]


# returns the guesses of the cutoff rule, a state is guessed to be from my bot when its edge share is below cutoff
def cutoff_guesses(shares, cutoff):
    guesses = []
    for share in shares:
        guesses.append(1 if share < cutoff else 0)
    return guesses


# returns the cutoff on the edge share with the best average accuracy on the training states, the single cutoff
# from the soft classification in 1d notes. every cutoff from 0.01 to 3 is tried
def best_cutoff(shares, labels):
    best = None
    best_accuracy = -1
    for i in range(1, 301):
        cutoff = round(0.01 * i, 2)
        score = accuracy(cutoff_guesses(shares, cutoff), labels)[2]
        if score > best_accuracy:
            best = cutoff
            best_accuracy = score
    return best


# the small cnn, one layer of 3 by 3 filters on the two maps, relu, average pooling over the whole map, then one
# weight for each filter and a sigmoid that gives the chance that a state is from my bot
class FootprintCNN(torch.nn.Module):
    # makes the filters and the weights with random starting values
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels=2, out_channels=FILTERS, kernel_size=3, padding=1)
        self.linear = torch.nn.Linear(FILTERS, 1)

    # returns the chance that each state in maps is from my bot
    def forward(self, maps):
        filtered = torch.relu(self.conv(maps))
        pooled = filtered.mean(dim=(2, 3))   # average pooling, one number for each filter and state
        return torch.sigmoid(self.linear(pooled)).squeeze(1)


# returns the cnn with its weights set by hand so that it is exactly the edge share cutoff. filter 1 puts 4 on the
# center of the ruled out map, 1 on the four neighbors of the possible map and a bias of minus 4, so after relu it
# counts the possible neighbors of every ruled out cell and gives 0 everywhere else. filter 2 puts 1 on the center of
# the ruled out map, so it marks the ruled out cells. the chance is above one half when the first average is below
# cutoff times the second, which is the same as the edge share being below cutoff
def hand_built_cnn(cutoff):
    model = FootprintCNN()
    with torch.no_grad():
        model.conv.weight.zero_()
        model.conv.bias.zero_()
        model.conv.weight[0][0][1][1] = 4
        model.conv.weight[0][1][0][1] = 1
        model.conv.weight[0][1][1][0] = 1
        model.conv.weight[0][1][1][2] = 1
        model.conv.weight[0][1][2][1] = 1
        model.conv.bias[0] = -4
        model.conv.weight[1][0][1][1] = 1
        model.linear.weight[0][0] = -SHARPNESS
        model.linear.weight[0][1] = SHARPNESS * cutoff
        model.linear.bias[0] = 0
    return model


# trains a cnn from a random start with gradient descent on the binary cross entropy and returns it. every step uses
# a random batch of training states, like get_batch in the class cnn notebook
def train_cnn(start, maps, labels):
    torch.manual_seed(start)
    random.seed(start)
    model = FootprintCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=STEP_SIZE)
    loss_function = torch.nn.BCELoss()
    targets = torch.tensor(labels, dtype=torch.float32)
    for step in range(EPOCHS * len(labels) // BATCH):
        batch = random.sample(range(len(labels)), BATCH)
        optimizer.zero_grad()
        loss = loss_function(model(maps[batch]), targets[batch])
        loss.backward()
        optimizer.step()
    return model


# returns the guesses of a cnn for every state in maps, 1 when the chance of my bot is above one half
def cnn_guesses(model, maps):
    with torch.no_grad():
        chances = model(maps).tolist()
    guesses = []
    for chance in chances:
        guesses.append(1 if chance > 0.5 else 0)
    return guesses


# returns the saved maps at the picked positions as one tensor of numbers for the cnn
def to_tensor(maps, picked):
    chosen = []
    for index in picked:
        chosen.append(maps[index])
    return torch.tensor(np.array(chosen), dtype=torch.float32)


# returns one row for every weight of the two filters of a cnn, and one row for each filter's bias
def filter_rows(name, model):
    weights = model.conv.weight.tolist()
    biases = model.conv.bias.tolist()
    rows = []
    for number in range(FILTERS):
        for channel in range(2):
            for i in range(3):
                for j in range(3):
                    rows.append([name, number + 1, ["ruled out", "possible"][channel], i, j,
                                 round(weights[number][channel][i][j], 3)])
        rows.append([name, number + 1, "bias", 0, 0, round(biases[number], 3)])
    return rows


# runs every part of question 1 and saves the tables in the results folder
def main():
    states = pd.read_csv("results/states.csv").values.tolist()
    episodes = pd.read_csv("results/episodes.csv").values.tolist()
    maps = np.load("data/maps.npy")

    pd.DataFrame(episode_table(states, episodes),
                 columns=["bot", "average moves", "average readings", "ships with fewer moves", "average edge share",
                          "decisions", "long walks", "long walk chance"]).to_csv("results/q1_episodes.csv", index=False)
    pd.DataFrame(footprint_pictures(states, maps), columns=["bot", "row offset", "col offset", "share ruled out"]
                 ).to_csv("results/q1_pictures.csv", index=False)

    # the cutoff, picked on every training state and tested on every test state
    train_shares = []
    train_labels = []
    test_shares = []
    test_labels = []
    for row in states:
        label = 1 if row[1] == "mine" else 0
        if row[0] < TRAIN_SHIPS:
            train_shares.append(row[7])
            train_labels.append(label)
        else:
            test_shares.append(row[7])
            test_labels.append(label)
    cutoff = best_cutoff(train_shares, train_labels)
    name = f"edge share below {cutoff}"
    table = [[name, "all 200 test ships", len(test_labels)] +
             accuracy(cutoff_guesses(test_shares, cutoff), test_labels)]

    # the cnn only uses the ships with saved maps, split into training, checking and test states
    picked = {"train": [], "check": [], "test": []}
    labels = {"train": [], "check": [], "test": []}
    shares = []   # the edge share of every test state with saved maps
    saved = 0
    for row in states:
        if row[0] % MAP_EVERY != 0:
            continue
        if row[0] < CHECK_SHIPS:
            part = "train"
        elif row[0] < TRAIN_SHIPS:
            part = "check"
        else:
            part = "test"
        picked[part].append(saved)
        labels[part].append(1 if row[1] == "mine" else 0)
        if part == "test":
            shares.append(row[7])
        saved += 1
    test_maps = to_tensor(maps, picked["test"])
    table.append([name, "every fourth test ship", len(shares)] +
                 accuracy(cutoff_guesses(shares, cutoff), labels["test"]))
    hand_built = hand_built_cnn(cutoff)
    table.append(["hand built cnn", "every fourth test ship", len(shares)] +
                 accuracy(cnn_guesses(hand_built, test_maps), labels["test"]))

    # the trained cnn, every start trains on ships 0 to 599 and the best one on ships 600 to 799 is kept
    train_maps = to_tensor(maps, picked["train"])
    check_maps = to_tensor(maps, picked["check"])
    starts = []
    best = None
    best_accuracy = -1
    for start in range(STARTS):
        model = train_cnn(start, train_maps, labels["train"])
        result = accuracy(cnn_guesses(model, check_maps), labels["check"])
        starts.append([start + 1] + result)
        print(f"cnn start {start + 1} on ships 600 to 799: {result}")
        if result[2] > best_accuracy:
            best = model
            best_accuracy = result[2]
    table.append([f"trained cnn, best of {STARTS} starts", "every fourth test ship", len(shares)] +
                 accuracy(cnn_guesses(best, test_maps), labels["test"]))

    pd.DataFrame(starts, columns=["start", "baseline states right %", "my states right %", "average %"]
                 ).to_csv("results/q1_cnn_starts.csv", index=False)
    pd.DataFrame(filter_rows("hand built", hand_built) + filter_rows("trained", best),
                 columns=["model", "filter", "map", "row", "col", "weight"]).to_csv("results/q1_cnn_filters.csv",
                                                                                   index=False)
    pd.DataFrame(table, columns=["model", "test states", "states", "baseline states right %", "my states right %",
                                 "average %"]).to_csv("results/q1_main.csv", index=False)
    print(pd.DataFrame(table))


if __name__ == "__main__":
    main()
