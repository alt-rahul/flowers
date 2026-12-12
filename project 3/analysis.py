import math
import os

import matplotlib
matplotlib.use("Agg")   # saves the charts as files instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd

# this file reads the csv files in the results folder. it saves the three charts used in the writeup in the plots folder

MINE_COLOR = "#4a3aa7"   # the color of my bot which is the same as in project 2


# takes a file name and saves the current chart with that name in the plots folder. then closes it
def save_chart(name):
    plt.savefig("plots/" + name, dpi=120, bbox_inches="tight")
    plt.close()


# takes the q1 pictures table. averages the share ruled out of the cells 0 to 5 steps away from the locatorbot for each
# bot. draws one line for each bot and saves the footprints plot
def plot_footprints(table):
    rows = table.values.tolist()
    plt.figure(figsize=(7, 4.5))
    bots = ["baseline", "mine"]
    for side in range(2):
        bot = bots[side]
        distances = []
        shares = []
        for distance in range(6):
            total = 0
            count = 0
            for name, row_offset, col_offset, share in rows:
                if name == bot and abs(row_offset) + abs(col_offset) == distance:
                    total += share
                    count += 1
            distances.append(distance)
            shares.append(total / count)
        if side == 0:
            plt.plot(distances, shares, color="#9a9a9a", marker="o", label="Baseline bot")
        else:
            plt.plot(distances, shares, color=MINE_COLOR, marker="o", label="My bot")
    plt.xlabel("Steps away from the LocatorBot")
    plt.ylabel("Share of states where the cell is ruled out")
    plt.title("How far the ruled out cells reach around the LocatorBot")
    plt.legend()
    save_chart("footprints.png")


# takes the q1 cnn filters table. draws the 3 by 3 weights of the two filters of the hand built cnn on the top row and
# the trained cnn on the bottom row. writes every weight in its cell and saves the cnn filters plot
def plot_filters(table):
    rows = table.values.tolist()
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    models = ["hand built", "trained"]
    for side in range(2):
        model = models[side]
        panel = 0
        for number in [1, 2]:
            bias = 0
            for name, filter_number, which, i, j, weight in rows:
                if name == model and filter_number == number and which == "bias":
                    bias = weight
            for which in ["ruled out", "possible"]:
                grid = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                for name, filter_number, map_name, i, j, weight in rows:
                    if name == model and filter_number == number and map_name == which:
                        grid[i][j] = weight
                biggest = 0.001   # the largest absolute weight so the colors are the same on both sides of 0
                for line in grid:
                    for weight in line:
                        biggest = max(biggest, abs(weight))
                axes[side][panel].imshow(grid, cmap="coolwarm", vmin=-biggest, vmax=biggest)
                for i in range(3):
                    for j in range(3):
                        axes[side][panel].text(j, i, f"{grid[i][j]:.1f}", ha="center", va="center")
                axes[side][panel].set_title(f"{model}, filter {number}\n{which} map, bias {bias:.1f}", fontsize=10)
                axes[side][panel].set_xticks([])
                axes[side][panel].set_yticks([])
                panel += 1
    figure.suptitle("The two 3 by 3 filters of the hand built cnn (top) and the trained cnn (bottom)")
    save_chart("cnn_filters.png")


# takes the q2 curve table and the q2 table. draws the lookup table and the network against the biggest probability.
# also draws the real average moves left of the test states in every group as dots and saves the q2 curve plot
def plot_curve(curve, table):
    plt.figure(figsize=(8, 5))
    plt.plot(list(curve["biggest prob"]), list(curve["table"]), color="#9a9a9a", linewidth=3, label="lookup table")
    plt.plot(list(curve["biggest prob"]), list(curve["network"]), color=MINE_COLOR, label="network made from the table")
    lowers = list(table["lowest biggest prob"])
    uppers = list(table["highest biggest prob"])
    middles = []
    for i in range(len(lowers)):
        middles.append(math.sqrt(lowers[i] * uppers[i]))   # the middle of the group on a log scale
    plt.scatter(middles, list(table["test average"]), color="black", s=12, label="real average of the test states")
    plt.xscale("log")
    plt.xlabel("Biggest probability on the map")
    plt.ylabel("Moves left to find the LostBot")
    plt.title("Predicted vs real moves left for my bot")
    plt.legend()
    save_chart("q2_curve.png")


# reads the csv files in the results folder and saves the three charts in the plots folder
def main():
    os.makedirs("plots", exist_ok=True)
    plot_footprints(pd.read_csv("results/q1_pictures.csv"))
    plot_filters(pd.read_csv("results/q1_cnn_filters.csv"))
    plot_curve(pd.read_csv("results/q2_curve.csv"), pd.read_csv("results/q2_table.csv"))


if __name__ == "__main__":
    main()
