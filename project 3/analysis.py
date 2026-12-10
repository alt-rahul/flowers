import matplotlib
matplotlib.use("Agg")   # saves the charts as files instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd

from question2 import CLUSTERS

# this file reads the csv files in the results folder and saves the charts in the plots folder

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


# draws one histogram for each bot on the same chart, bins is the list of edges of the bars
def two_histograms(table, column, bins, xlabel, ylabel, title, filename):
    plt.figure(figsize=(8, 5))
    plt.hist(values_for_bot(table, "baseline", column), bins=bins, alpha=0.6, color=BASELINE_COLOR,
             label="baseline bot")
    plt.hist(values_for_bot(table, "mine", column), bins=bins, alpha=0.6, color=MINE_COLOR, label="my bot")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    save_chart(filename)


# draws the accuracy on each bots test states for every group of readings so far
def plot_accuracy_by_readings(table):
    plt.figure(figsize=(8, 5))
    groups = list(table["readings so far"])
    plt.plot(groups, list(table["baseline states right %"]), marker="o", color=BASELINE_COLOR, label="baseline states")
    plt.plot(groups, list(table["my states right %"]), marker="o", color=MINE_COLOR, label="my states")
    plt.xlabel("Detector uses so far")
    plt.ylabel("Test states labeled correctly (%)")
    plt.title("Logistic regression accuracy by how far into the search the state is")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid()
    save_chart("accuracy_by_readings.png")


# draws the elbow plot, the average distance from every training state to its center for every number of clusters
def plot_elbow(table):
    plt.figure(figsize=(8, 5))
    plt.plot(list(table["clusters"]), list(table["average distance to center"]), marker="o", color=MINE_COLOR)
    plt.axvline(CLUSTERS, color="gray", linestyle="--", label=f"{CLUSTERS} clusters, the elbow")
    plt.xlabel("Number of clusters")
    plt.ylabel("Average distance to the center (scaled)")
    plt.title("Elbow plot for k means on my bot's training states")
    plt.legend()
    plt.grid()
    save_chart("elbow.png")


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


# returns the number in the bonus summary table for the row called name and the given column
def summary_value(table, name, column):
    names = list(table[table.columns[0]])
    values = list(table[column])
    for i in range(len(names)):
        if names[i] == name:
            return float(values[i])


# draws the average moves and half the average detector uses of my bot and the model bots on the test ships
def plot_bonus_cost(table):
    columns = ["model at long walks", "model at every step", "model at every step with 50 clusters"]
    names = ["my bot", "model at\nlong walks", "model at\nevery step", "model at every step\nwith 50 clusters"]
    move_costs = [summary_value(table, "average moves of my bot", columns[0])]
    reading_costs = [0.5 * summary_value(table, "average readings of my bot", columns[0])]
    for column in columns:
        move_costs.append(summary_value(table, "average moves with the model", column))
        reading_costs.append(0.5 * summary_value(table, "average readings with the model", column))
    spots = []
    left_spots = []    # where the move bars go
    right_spots = []   # where the detector bars go
    for i in range(len(names)):
        spots.append(i)
        left_spots.append(i - 0.2)
        right_spots.append(i + 0.2)
    plt.figure(figsize=(8, 5))
    plt.bar(left_spots, move_costs, width=0.4, color="#5c5c5c", label="moves")
    plt.bar(right_spots, reading_costs, width=0.4, color="#9a9a9a", label="1/2 x detector uses")
    plt.xticks(spots, names)
    plt.ylabel("Average cost")
    plt.title("Where the cost goes on the 200 test ships")
    plt.legend()
    save_chart("bonus_cost.png")


# draws the moves saved per search at long walks for every number of most likely cells the model compares
def plot_bonus_tuning(table):
    plt.figure(figsize=(8, 5))
    plt.plot(list(table["cells compared"]), list(table["moves saved per ship"]), marker="o", color=MINE_COLOR)
    plt.xlabel("Most likely cells the model compares at a long walk")
    plt.ylabel("Moves saved per search")
    plt.title("Tuning the bonus model on training ships 600 to 799")
    plt.grid()
    save_chart("bonus_tuning.png")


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


# reads the results and draws every chart
def main():
    episodes = pd.read_csv("results/episodes.csv")
    states = pd.read_csv("results/states.csv")
    bins = []
    for i in range(31):
        bins.append(100 * i)   # bars 100 moves wide from 0 to 3000
    two_histograms(episodes, "moves", bins, "Moves to find the LostBot", "Number of searches",
                   "Moves per search on the same 1000 ships", "moves_per_search.png")
    bins = []
    for i in range(41):
        bins.append(0.025 * i)   # bars 0.025 wide from 0 to 1
    two_histograms(states, "islands_per_zero", bins, "Footprint islands per zero cell", "Number of states",
                   "Footprint islands per zero cell in every state", "islands.png")
    plot_accuracy_by_readings(pd.read_csv("results/q1_by_readings.csv"))
    plot_elbow(pd.read_csv("results/q2_elbow.csv"))
    plot_clusters(pd.read_csv("results/q2_clusters.csv"))
    plot_bonus_cost(pd.read_csv("results/bonus_summary.csv"))
    plot_bonus_tuning(pd.read_csv("results/bonus_tuning.csv"))
    plot_pca(pd.read_csv("results/q1_pca.csv"))


if __name__ == "__main__":
    main()
