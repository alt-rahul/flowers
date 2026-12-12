import random

import numpy as np
import pandas as pd
import torch

from generate import MAP_EVERY

# this file reads the states file and the episodes file. it also reads the maps file. it saves the question 1 tables in
# the results folder. ships 0 to 799 are for training and ships 800 to 999 are for testing. the cnn trains on ships 0 to
# 599 and ships 600 to 799 pick the best random start

TRAIN_SHIPS = 800
CHECK_SHIPS = 600   # the cnn trains on ships below this
WINDOW = 5          # the picture goes 5 cells each way from the locatorbot so it is 11 by 11
FILTERS = 2
STARTS = 5
EPOCHS = 30         # every training state is used about this many times
BATCH = 500
STEP_SIZE = 0.05
SHARPNESS = 1000    # makes the sigmoid of the hand built cnn almost a cutoff


# takes the rows of the states file and the episodes file. adds up the moves and readings of each bot. also adds up the
# edge shares and long walks. returns one row for each bot with its averages and the ships where it used fewer moves.
# also its decisions and long walks. also long walks divided by decisions
def episode_table(states, episodes):
    totals = {"baseline": [0, 0, 0], "mine": [0, 0, 0]}   # moves and readings. also ships with fewer moves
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
            # every state except the last one of a search is a decision
            if i + 1 < len(states) and states[i + 1][0] == row[0] and states[i + 1][1] == bot:
                decisions += 1
                if abs(states[i + 1][2] - row[2]) + abs(states[i + 1][3] - row[3]) > 1:
                    long_walks += 1
        table.append([bot, round(totals[bot][0] / searches, 1), round(totals[bot][1] / searches, 1), totals[bot][2],
                      round(shares / count, 3), decisions, long_walks, round(long_walks / decisions, 3)])
    return table


# takes the rows of the states file and the saved maps. adds up the ruled out map in the 11 by 11 window around the
# locatorbot for every training state with saved maps. returns one row for every bot and cell of the window with the
# share of states where that cell is ruled out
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
                    if map_row >= 0 and map_row < len(ruled_out) and map_col >= 0 and map_col < len(ruled_out):
                        totals[row[1]][i][j] += ruled_out[map_row][map_col]
        saved += 1
    table = []
    for bot in ["baseline", "mine"]:
        for i in range(size):
            for j in range(size):
                table.append([bot, i - WINDOW, j - WINDOW, round(totals[bot][i][j] / counts[bot], 4)])
    return table


# takes two lists of 0 and 1 where 1 means my bot. the first list is the guesses and the second is the real labels.
# returns the percent right on the baseline states and on my states. also returns the average of the two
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


# takes a list of edge shares and a cutoff. returns a list with 1 for every share below the cutoff and 0 otherwise
def cutoff_guesses(shares, cutoff):
    guesses = []
    for share in shares:
        if share < cutoff:
            guesses.append(1)
        else:
            guesses.append(0)
    return guesses


# takes the edge shares and labels of the training states and tries every cutoff from 0.01 to 3. returns the one with
# the best average accuracy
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


# the cnn. it slides 3 by 3 filters over the two maps and applies a relu. then it averages every filter over the whole
# map. last it gives one weight to each filter and applies a sigmoid
class FootprintCNN(torch.nn.Module):
    # makes the filters and the weights with random starting values
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels=2, out_channels=FILTERS, kernel_size=3, padding=1)
        self.linear = torch.nn.Linear(FILTERS, 1)

    # takes a tensor of pairs of maps and returns the chance that each one is from my bot
    def forward(self, maps):
        filtered = torch.relu(self.conv(maps))
        pooled = filtered.mean(dim=(2, 3))   # the average of every filter over the whole map
        return torch.sigmoid(self.linear(pooled)).squeeze(1)


# takes a cutoff and sets the weights of a new cnn by hand. returns that cnn. filter 1 counts the possible neighbors of
# every ruled out cell and filter 2 marks every ruled out cell. the chance is above one half when the edge share is
# below the cutoff
def hand_built_cnn(cutoff):
    model = FootprintCNN()
    with torch.no_grad():
        model.conv.weight.zero_()
        model.conv.bias.zero_()
        model.conv.weight[0][0][1][1] = 4   # 4 on the center of the ruled out map
        model.conv.weight[0][1][0][1] = 1   # 1 on the four neighbors of the possible map
        model.conv.weight[0][1][1][0] = 1
        model.conv.weight[0][1][1][2] = 1
        model.conv.weight[0][1][2][1] = 1
        model.conv.bias[0] = -4             # so cells that are not ruled out give 0 after relu
        model.conv.weight[1][0][1][1] = 1   # 1 on the center of the ruled out map
        model.linear.weight[0][0] = -SHARPNESS
        model.linear.weight[0][1] = SHARPNESS * cutoff
        model.linear.bias[0] = 0
    return model


# takes a seed and the training maps. also takes their labels. trains a new cnn with random batches and the binary cross
# entropy loss. returns the trained cnn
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


# takes a cnn and a tensor of maps. returns a list with 1 for every state whose chance is above one half and 0 otherwise
def cnn_guesses(model, maps):
    with torch.no_grad():
        chances = model(maps).tolist()
    guesses = []
    for chance in chances:
        if chance > 0.5:
            guesses.append(1)
        else:
            guesses.append(0)
    return guesses


# takes the saved maps and a list of positions. returns the maps at those positions as one tensor
def to_tensor(maps, picked):
    chosen = []
    for index in picked:
        chosen.append(maps[index])
    return torch.tensor(np.array(chosen), dtype=torch.float32)


# takes a name and a cnn. returns one row for every weight of its two filters and one row for each filter bias
def filter_rows(name, model):
    weights = model.conv.weight.tolist()
    biases = model.conv.bias.tolist()
    rows = []
    for number in range(FILTERS):
        for channel in range(2):
            if channel == 0:
                map_name = "ruled out"
            else:
                map_name = "possible"
            for i in range(3):
                for j in range(3):
                    rows.append([name, number + 1, map_name, i, j, round(weights[number][channel][i][j], 3)])
        rows.append([name, number + 1, "bias", 0, 0, round(biases[number], 3)])
    return rows


# reads the results and runs every part of question 1. saves the q1 episodes file and the q1 pictures file in the
# results folder. also saves the q1 main file and the q1 cnn starts file. also saves the q1 cnn filters file
def main():
    states = pd.read_csv("results/states.csv").values.tolist()
    episodes = pd.read_csv("results/episodes.csv").values.tolist()
    maps = np.load("data/maps.npy")

    pd.DataFrame(episode_table(states, episodes),
                 columns=["bot", "average moves", "average readings", "ships with fewer moves", "average edge share",
                          "decisions", "long walks", "long walk chance"]).to_csv("results/q1_episodes.csv", index=False)
    pd.DataFrame(footprint_pictures(states, maps), columns=["bot", "row offset", "col offset", "share ruled out"]
                 ).to_csv("results/q1_pictures.csv", index=False)

    # the cutoff is picked on every training state and tested on every test state
    train_shares = []
    train_labels = []
    test_shares = []
    test_labels = []
    for row in states:
        if row[1] == "mine":
            label = 1
        else:
            label = 0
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

    # the cnn only uses the ships with saved maps. their states are split into three parts by ship number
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
        if row[1] == "mine":
            labels[part].append(1)
        else:
            labels[part].append(0)
        if part == "test":
            shares.append(row[7])
        saved += 1
    test_maps = to_tensor(maps, picked["test"])
    table.append([name, "every fourth test ship", len(shares)] +
                 accuracy(cutoff_guesses(shares, cutoff), labels["test"]))
    hand_built = hand_built_cnn(cutoff)
    table.append(["hand built cnn", "every fourth test ship", len(shares)] +
                 accuracy(cnn_guesses(hand_built, test_maps), labels["test"]))

    # every start trains on ships 0 to 599 and the best one on ships 600 to 799 is kept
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
