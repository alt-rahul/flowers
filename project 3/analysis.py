import math
import os

import matplotlib
matplotlib.use("Agg")   # saves the charts as files instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd

# this file reads the csv files in the results folder and saves the three charts used in the writeup in the plots
# folder

MINE_COLOR = "#4a3aa7"   # the color of my bot, the same as project 2


# takes a file name, saves the current chart with that name in the plots folder and closes it
def save_chart(name):
    plt.savefig("plots/" + name, dpi=120, bbox_inches="tight")
    plt.close()


# takes the q1_pictures table, draws the 11 by 11 share ruled out of each bot side by side and saves footprints.png
def plot_footprints(table):
    rows = table.values.tolist()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    bots = ["baseline", "mine"]
    for side in range(2):
        bot = bots[side]
        picture = []
        for i in range(11):
            picture.append([0] * 11)
        for name, row_offset, col_offset, share in rows:
            if name == bot:
                picture[row_offset + 5][col_offset + 5] = share
        image = axes[side].imshow(picture, cmap="Greys", vmin=0, vmax=1)
        if side == 0:
            axes[side].set_title("Baseline bot")
        else:
            axes[side].set_title("My bot")
        axes[side].set_xticks([0, 5, 10], ["-5", "0", "5"])
        axes[side].set_yticks([0, 5, 10], ["-5", "0", "5"])
    figure.colorbar(image, ax=axes, label="Share of states where the cell is ruled out")
    figure.suptitle("Average footprints around the LocatorBot, which is at the center")
    save_chart("footprints.png")


# takes the q1_cnn_filters table, draws the 3 by 3 weights of the two filters of the hand built cnn on the top row
# and the trained cnn on the bottom row with every weight written in its cell, and saves cnn_filters.png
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
                biggest = 0.001   # the largest absolute weight, so the colors are the same on both sides of 0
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


# takes the q2_curve table and the q2_table table, draws the lookup table and the network against the biggest
# probability with the real average moves left of the test states in every group as dots, and saves q2_curve.png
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
