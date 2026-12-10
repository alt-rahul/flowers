Rahul Rajkumar. NetID: rr1437

# Learning From the Searches

## Introduction

Before I answer each question, I will provide a brief overview of how I built this project. This codebase reuses the ship, the BFS, the type B detector and both strategies from project 2 without any changes, and as a check it gives exactly the same moves and detections as my project 2 results on the first 25 ships. The data comes from the type B detector with alpha = 0.1, since that is where my strategy had its lowest cost in project 2 (309.3 compared to 885.7 for the baseline). The two bots are:

- **The baseline bot** (the bot suggested for this task) walks to the most likely cell after every detection.
- **My bot** (warmer or colder) moves to the warmest adjacent cell after every detection. If no adjacent cell is warmer, it is at the top of a hill, so it walks to the most likely cell like the baseline. I call these the long walks.

Both bots search the same 1000 ships of size 50 by 50, from the same starting cell, with the LostBot in the same cell and the same detector seed, so any difference between two episodes comes from the bot. A state is the map, the probability of every cell and the location of the LocatorBot. I record one right after every detection, since that is the only time the probabilities change, and it is also when the bot decides where to go next. This gives 99,994 states (35,716 from the baseline and 64,278 from my bot), and for each one I also save the number of moves the bot still needed to find the LostBot.

Ships 0 to 799 are used for training and ships 800 to 999 are only used for testing. I split by ship and not by state, because two states from the same search are almost the same, so the test would partly be checking memory. Whenever I tuned a setting, I trained on ships 0 to 599 and checked on ships 600 to 799, so the test ships were never used to pick anything. As per instructions, I implemented every model myself, and only used numpy for the matrix math and its eigenvalue solver.

## Q1 - Telling the Bots Apart

To answer the question directly, yes, there is a meaningful difference between the episodes, since my bot's episodes are about a third as long as the baseline's. Individual states can also be told apart, with «MAIN»% of the test states labeled correctly. However, the difference is not in the probabilities themselves, but in the footprints each bot leaves behind on the map.

### The episodes

| | Baseline bot | My bot |
|---|---|---|
| Average moves | 809.2 | 285.0 |
| Median moves | 714 | 260 |
| Average detections | 36.7 | 65.3 |
| Moves between two detections | 22.0 | 4.4 |

Based on the table, my bot makes about a third of the moves of the baseline, but it is not better on every single search, only on 870 of the 1000 ships. It uses the detector almost twice as often, but only moves 4.4 cells between detections, while the baseline walks 22.0. In the histogram, 958 of my bot's searches take 600 moves or less, while 298 of the baseline's take more than 1000.

![Moves per search](plots/moves_per_search.png)

*This histogram shows the number of moves of every search, for both bots on the same 1000 ships.*

### Looking at the raw states

A state is very high dimensional, since a 50 by 50 ship has 2500 probabilities. To look at the raw data, I used PCA from the unsupervised learning lecture, which finds the directions where the maps spread out the most (the eigenvectors of X transpose X), and drew every state along the first two directions.

![PCA of the maps](plots/pca_maps.png)

*This scatter plot shows the whole map of every state from every fourth ship, along its first two PCA directions.*

The two bots' states lie right on top of each other, so the raw maps do not show a difference. Also, the first two directions only hold «S1»% and «S2»% of the spread of the maps, so a map can not be summed up by a few directions.

### Representing a state

So I tried three kinds of representations, from the raw map down to a single number:

1. **The raw map.** The 2500 probabilities, the 11 by 11 window of probabilities around the LocatorBot (121 numbers), and the first 20 or 2 PCA directions.
2. **Eleven summary numbers** that describe the probabilities compared to where the LocatorBot is, so they mean the same thing on every ship. The two most useful are the walking distance (the probability of every cell times its BFS moves from the LocatorBot, added up) and spread 90 (how many cells it takes to hold 90% of the probability). The others are spread 50, the biggest probability, the moves to the most likely cell, the possible cells, the zero cells, the share of neighbors that are zero, the neighbors' probability, the probability within 5 moves and the warmth from project 2.
3. **Footprint islands**, a single number I came up with.

Every time a bot runs the detector and does not find the LostBot, its cell drops to 0, and after a no ping its four neighbors also drop to 0, since a ping at distance 1 is certain. These zero cells are the footprints the bot leaves behind, while cells it only walks through keep their probability. I group the zero cells that touch each other into islands with the BFS from project 1, which is the same idea as the connected components in DBSCAN from the unsupervised learning lecture. Then I divide by the number of zero cells, so the number is about the shape of the footprints and not the length of the search. To make this easier to understand, let's assume a small ship with every cell open, where every detection gives no ping (0 is a zero cell):

1. My bot runs the detector in the middle cell. That cell and its four neighbors drop to 0, so there are 5 zero cells in 1 island.
2. It moves to the warmest neighbor on the right, which is already a zero cell, and runs the detector. Its three other neighbors drop to 0, so there are 8 zero cells, still in 1 island.
3. One more step gives 11 zero cells in 1 island, so 1 / 11 = 0.09 islands per zero cell.

```
my bot after 3 detections
. . . . . . .
. . 0 0 0 . .
. 0 0 0 0 0 .
. . 0 0 0 . .
. . . . . . .
```

4. The baseline also starts with 5 zero cells, but then it walks far to the most likely cell without using the detector on the way, so each detection leaves a new, separate island. After three detections it has 15 zero cells in 3 islands, so 3 / 15 = 0.2.

```
baseline bot after 3 detections
. 0 . . . . . . . . . . .
0 0 0 . . . . . . 0 . . .
. 0 . . . . . . 0 0 0 . .
. . . . . . . . . 0 . . .
. . . . 0 . . . . . . . .
. . . 0 0 0 . . . . . . .
. . . . 0 . . . . . . . .
```

5. After a ping, only the bot's cell drops to 0. For my bot this cell still touches the trail, but for the baseline it is a new island of one cell, which pushes its number even higher.

### The models

To tell the states apart, I used logistic regression from the classification models lecture:

$$P(\text{the state is from my bot}) = \sigma(w_0 + w_1 x_1 + \dots + w_n x_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

Each input number gets a weight, the weighted sum is squashed between 0 and 1, and a state is labeled as my bot's when the result is at least 1/2. The weights are learned with gradient descent on the binary cross entropy loss, and every input is first scaled with its training mean and standard deviation so one step size works for all of them. I tuned the step size and the number of steps on ships 600 to 799: all 9 settings I tried (step sizes 0.05, 0.5 and 2, with 200, 2000 and 5000 steps) got between «TLO»% and «THI»%, so the setting barely matters, and I used a step size of 0.5 with 2000 steps. As a second and simpler model, I also tried a single cutoff on the footprint islands, picked on the training ships.

I report the accuracy on each bot's states separately, because 64% of the states are from my bot, so always guessing my bot would already get 64% of them right. The average of the two makes guessing worth 50%.

### The results

| Model, on the 200 test ships | Baseline states right | My states right | Average |
|---|---|---|---|
| Logistic regression on the islands and 11 summary numbers | «LB»% | «LM»% | «MAIN»% |
| My bot if islands per zero cell is below «CUT» | «CB»% | «CM»% | «CA»% |

To see which representation matters, I also compared all of them with logistic regression on every fourth ship (200 training ships and 50 test ships), since the full maps of all 1000 ships did not fit in memory.

| Inputs | Baseline states right | My states right | Average |
|---|---|---|---|
| Footprint islands (1 number) | 90.2% | 95.7% | 92.9% |
| Summary (11 numbers) | 43.9% | 86.6% | 65.3% |
| Islands and summary (12 numbers) | 92.8% | 97.3% | 95.0% |
| 11 by 11 window (121 numbers) | 3.3% | 97.2% | 50.3% |
| Whole map (2500 numbers) | 68.7% | 43.7% | 56.2% |
| PCA of the whole map (20 numbers) | 2.5% | 96.6% | 49.6% |
| PCA of the whole map (2 numbers) | 0.0% | 100.0% | 50.0% |

Based on the tables, the footprint islands do almost all of the work. Alone they get 92.9%, a single cutoff on them gets «CA»%, and the 11 summary numbers only add a little on top. However, the raw map and both smaller versions of it did not work: the window and PCA models almost always guess my bot, and the whole map only gets 56.2%. The summary numbers alone get 65.3%, but mostly by recognizing my bot's states (only 43.9% of the baseline's are right).

![Accuracy by detections](plots/accuracy_by_readings.png)

*This line plot shows the share of test states labeled correctly, by how many detections the bot has done so far.*

The first state of every search is exactly the same for both bots, so no model can tell those apart, and with only 1 or 2 detections the model gets 68.5% of the baseline's states and 56.5% of mine right. From the 6th detection on, it gets at least 94.6% of both, since by then the footprints have formed.

### Structural differences

To answer directly, yes, there are three meaningful structural differences:

1. **The footprints.** My bot's states have 0.104 islands per zero cell on average and the baseline's have 0.312, and the histogram below shows they barely overlap. The model gives this number a weight of -4.26, while the next biggest weight is only 0.76 (spread 90).
2. **How far the bot walks between detections**, 4.4 moves for my bot and 22.0 for the baseline. A single state does not store this, but the footprints are what it leaves behind.
3. **The probabilities only differ a little.** My bot's are slightly more concentrated (441 cells hold 90% of the probability on average, compared to 537) since it uses the detector more often, but the walking distance is almost the same (25.8 compared to 24.0).

![Footprint islands](plots/islands.png)

*This histogram shows the footprint islands per zero cell of every state, for both bots.*

I think the probabilities look alike because both bots use the exact same Bayes update, so they mostly depend on where the LostBot is and how lucky the pings were, not on which bot ran the detector. The whole map probably fails because the probability sits somewhere different on every ship, so a weight on one cell means something different in every search, and PCA keeps where the probability is and not which bot made it. The window does include part of the trail, but a weighted sum can not see whether the zero cells touch each other. The footprint islands work because they are about where the bot used the detector, which is the one thing that actually depends on the bot.

## Q2 - Predicting the Number of Moves

To answer the question directly, yes, on average. My model predicts the moves my bot still needs with an average error of 74.0 moves on 200 ships it never saw, compared to 100.7 for always guessing the training average and 137.0 for random guesses.

### a) The features

I used two numbers, the walking distance and spread 90:

$$\text{walking distance} = \sum_{\text{open cells } c} P(c) \times \text{moves from the LocatorBot to } c$$

The idea is that the moves left are roughly the walk to the LostBot, plus extra moves for not knowing exactly where it is. These two are among the summary numbers that go along with the moves left the most on the training states:

| Input | Correlation with moves left |
|---|---|
| Spread 90 | 0.651 |
| Warmth | -0.630 |
| Walking distance | 0.629 |
| Spread 50 | 0.628 |
| Moves to the most likely cell | 0.595 |

The other six are weaker, between -0.47 and 0.37. I picked these two because they measure different things, how far away the probability is and how spread out it is. Warmth mostly repeats the walking distance (their correlation is -0.922), and spread 50 mostly repeats spread 90 (0.977). I did not use the moves or detections so far, since they are not part of the state.

### b) The model

I used k means from the unsupervised learning lecture to group states that look alike, and predicted each group's average moves left. The question asks for the average number of moves, and a cluster's average is exactly that for the states in it. The steps are:

1. Scale both numbers with their training mean and standard deviation, so they count the same.
2. Run k means on the 51,501 training states of my bot: start with k random states as the centers, put every state with its closest center, move each center to the average of its states, and repeat until no state changes cluster.
3. The prediction of each cluster is the average moves left of its training states, and a new state gets the prediction of its closest center.

To pick k, I used the elbow plot from the same lecture on the training states. Going from 1 to 4 clusters cuts the average distance to the centers from 1.27 to 0.41, but going all the way to 50 only cuts it to 0.12, so I used 4 clusters.

![Elbow plot](plots/elbow.png)

*This line plot shows the average distance from every training state to its center, for each number of clusters.*

Now I'll provide an example, using my bot's state after its 10th detection on test ship 850:

1. Its walking distance is 16.03 moves, and 379 cells hold 90% of the probability.
2. Scaled with the training means (25.74 and 440.44) and standard deviations (17.72 and 406.09), this is (-0.55, -0.15).
3. Its distances to the 4 centers are 0.79, 0.51, 1.79 and 2.63, so cluster 2 is the closest.
4. The prediction is cluster 2's average, 142.6 moves. My bot actually needed 165.

### Other features and models

To check these choices, I also ran k means with 4 clusters on other inputs, and linear regression from the intro to supervised learning lecture, which finds the straight line formula with the smallest squared error.

| Inputs | k means test error | Linear regression test error |
|---|---|---|
| Walking distance | 75.4 | 74.4 |
| Walking distance and spread 90 | 74.0 | 71.4 |
| All 11 summary numbers | 75.2 | 71.2 |

Adding spread 90 to the walking distance helps both models, but adding the other 9 numbers does not help (k means even gets worse), so two numbers are enough. However, linear regression is slightly better (moves left = 2.09 x walking distance + 0.138 x spread 90 + 29.8), and so is k means with 50 clusters (71.2). I kept 4 clusters anyway, because that is where the elbow is, the gain is only about 3 moves, and with 4 clusters every prediction can be checked against the real average of its test states below.

### Better than random guesses, and generalizing

| Prediction | Average error (moves) |
|---|---|
| Random guess (the moves left of a random training state) | 137.0 |
| The average moves left of the training states | 100.7 |
| k means, on the training states | 72.7 |
| k means, on the test states | 74.0 |

The average error is the mean absolute error, and the first two and the last row are on the 12,777 test states of my bot. Based on the table, the model did learn something meaningful about the relationships in the data, since its error is 46% smaller than random guesses and 27% smaller than always guessing the average. It also generalizes well, since on ships it never saw its error is only 1.3 moves bigger than on the training ships.

| Cluster | Walking distance | Spread 90 | Training states | Prediction | Test states | Real test average |
|---|---|---|---|---|---|---|
| 1 | 10.24 | 86.5 | 23,097 | 61.2 | 5,665 | 63.3 |
| 2 | 25.11 | 389.1 | 10,844 | 142.6 | 2,779 | 139.3 |
| 3 | 37.02 | 926.5 | 8,541 | 236.7 | 2,051 | 220.7 |
| 4 | 55.51 | 948.2 | 9,019 | 271.1 | 2,282 | 274.7 |

![Clusters](plots/clusters.png)

*This bar chart shows each cluster's prediction next to the real average moves left of the test states in it.*

For three of the four clusters, the prediction is within 3.6 moves of the real average on the test states, and cluster 3 is off by 16. The error can not get close to 0, because from the same state the LostBot could be in many cells and the pings are random, so my bot might need 20 moves or 400, and a model can only predict the average. I think these two numbers work because a search ends with a walk to the LostBot, and the more spread out the probability is, the more of the ship the bot has to check first. Cluster 3 is probably off by more because its states have a big spread, so they are mostly early in a search, where the moves left vary the most.

## Bonus - A Better Action?

«BONUS»
