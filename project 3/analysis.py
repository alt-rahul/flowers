import matplotlib
matplotlib.use("Agg")   # saves the charts as files instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd

# this file reads the csv files in the results folder and saves the four charts used in the writeup in the plots folder

# the color of each bot, the same as project 2
BASELINE_COLOR = "#2a78d6"
MINE_COLOR = "#4a3aa7"


# saves the current chart in the plots folder and closes it
def save_chart(name):
    plt.savefig("plots/" + name, dpi=120, bbox_inches="tight")
    plt.close()


# returns the values of column for the rows of table where the bot column is bot
def values_for_bot(table, bot, column):
    bots = list(table["bot"])
    values = list(table[column])
    picked = []
    for i in range(len(bots)):
        if bots[i] == bot:
            picked.append(values[i])
    return picked


# draws the first two pca coordinates of the whole map of every state, one color for each bot
def plot_pca(table):
    plt.figure(figsize=(8, 5))
    plt.scatter(values_for_bot(table, "baseline", "first"), values_for_bot(table, "baseline", "second"), s=2,
                alpha=0.3, color=BASELINE_COLOR, label="baseline bot")
    plt.scatter(values_for_bot(table, "mine", "first"), values_for_bot(table, "mine", "second"), s=2, alpha=0.3,
                color=MINE_COLOR, label="my bot")
    plt.xlabel("First PCA direction")
    plt.ylabel("Second PCA direction")
    plt.title("The whole map of every state after PCA")
    plt.legend(markerscale=5)
    save_chart("pca_maps.png")


# draws one histogram of the footprint islands per zero cell for each bot, with bars 0.025 wide from 0 to 1
def plot_islands(table):
    bins = []
    for i in range(41):
        bins.append(0.025 * i)
    plt.figure(figsize=(8, 5))
    plt.hist(values_for_bot(table, "baseline", "islands_per_zero"), bins=bins, alpha=0.6, color=BASELINE_COLOR,
             label="baseline bot")
    plt.hist(values_for_bot(table, "mine", "islands_per_zero"), bins=bins, alpha=0.6, color=MINE_COLOR,
             label="my bot")
    plt.xlabel("Footprint islands per zero cell")
    plt.ylabel("Number of states")
    plt.title("Footprint islands per zero cell in every state")
    plt.legend()
    save_chart("islands.png")


# draws two bars for every cluster, the prediction from the training states and the real average on the test states
def plot_clusters(table):
    spots = list(range(len(table)))
    predictions = list(table["prediction"])
    test_averages = list(table["test average"])
    names = []
    left_spots = []    # where the prediction bars go
    right_spots = []   # where the test average bars go
    for i in range(len(table)):
        names.append(f"cluster {i + 1}")
        left_spots.append(i - 0.2)
        right_spots.append(i + 0.2)
    plt.figure(figsize=(8, 5))
    plt.bar(left_spots, predictions, width=0.4, color="#5c5c5c", label="prediction")
    plt.bar(right_spots, test_averages, width=0.4, color="#9a9a9a",
            label="real average on the test states")
    plt.xticks(spots, names)
    plt.ylabel("Moves left")
    plt.title("Predicted vs real average moves left for each cluster")
    plt.legend()
    save_chart("clusters.png")


# draws the moves saved per search at long walks for every number of most likely cells the model compares
def plot_bonus_tuning(table):
    plt.figure(figsize=(8, 5))
    plt.plot(list(table["cells compared"]), list(table["moves saved per ship"]), marker="o", color=MINE_COLOR)
    plt.xlabel("Most likely cells the model compares at a long walk")
    plt.ylabel("Moves saved per search")
    plt.title("Tuning the bonus model on training ships 600 to 799")
    plt.grid()
    save_chart("bonus_tuning.png")


# reads the results and draws every chart
def main():
    plot_pca(pd.read_csv("results/q1_pca.csv"))
    plot_islands(pd.read_csv("results/states.csv"))
    plot_clusters(pd.read_csv("results/q2_clusters.csv"))
    plot_bonus_tuning(pd.read_csv("results/bonus_tuning.csv"))


if __name__ == "__main__":
    main()
