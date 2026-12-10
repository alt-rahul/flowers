Rahul Rajkumar. NetID: rr1437

# Learning From the Searches

## Introduction

Before I answer each question, I will provide a brief overview of how I built this project. This codebase reuses the code from project 2 without any changes, so the ship, the BFS, the type B detector and both strategies come from the same files and every search runs exactly the same way as before. As a check, the project 3 code gives exactly the same moves and detections as my project 2 results on the first 25 ships, for both bots. The data comes from the type B (probabilistic) detector with alpha = 0.1, since that is where my strategy had its lowest cost in project 2 (309.3 compared to 885.7 for the baseline).

The two bots are the same as in project 2:

- **The baseline bot** (the bot suggested for this task) walks to the most likely cell after every detection and runs the detector there.
- **My bot** uses warmer or colder. After every detection it moves to the warmest adjacent cell. If none of them is warmer than where it is, it is at the top of a hill, so it walks to the most likely cell like the baseline. I call these the long walks, and they come back in the bonus question.

Both bots search the same 1000 ships of size 50 by 50. On every ship, both bots start in the same cell, the LostBot is in the same cell and the detector uses the same random seed, so any difference between two episodes comes from the bot and not from the ship. Like project 2, the experiments run one ship on each core of the computer at the same time.

An episode is the sequence of states over one search, and a state is the map, the probability of every cell and the location of the LocatorBot. I record a state right after every detection, since the probabilities only change when the detector is used, and that is also when the bot decides where to go next. Recording after every move would mostly give copies of the same probabilities with the location moved one cell along the BFS path. This gives 99,994 states, 35,716 from the baseline bot and 64,278 from my bot. For every state I also save the number of moves the bot still needed to find the LostBot, which is what question 2 predicts.

Ships 0 to 799 are only used for training and ships 800 to 999 are only used for testing. I split by ship instead of by state, because two states from the same search are almost the same. If one of them was in training and the other in testing, the test would be checking memory and not learning. As per instructions, I implemented every model myself (logistic regression, k means and PCA), and only used numpy for the matrix math and its eigenvalue solver for PCA.

## Q1 - Telling the Bots Apart

To answer the question directly, yes, there is a meaningful difference between the episodes of my bot and the episodes of the baseline bot, since my bot's episodes are about a third as long. Individual states can also be told apart: logistic regression labels 95.8% of the states from the 200 test ships correctly. The meaningful structural difference is not in the probabilities themselves, but in the footprints each bot leaves behind on the map.

### The episodes

| | Baseline bot | My bot |
|---|---|---|
| Average moves | 809.2 | 285.0 |
| Median moves | 714 | 260 |
| Average detections | 36.7 | 65.3 |
| Moves between two detections | 22.0 | 4.4 |

Based on the table, my bot makes about a third of the moves of the baseline. However, it is not better on every single search, only on 870 of the 1000 ships. My bot uses the detector almost twice as often, but it only moves 4.4 cells between two detections, while the baseline walks 22.0. The histogram below shows the same thing: 958 of my bot's 1000 searches take 600 moves or less, while 298 of the baseline's searches take more than 1000 moves.

![Moves per search](plots/moves_per_search.png)

*This histogram shows the number of moves of every search for both bots on the same 1000 ships.*

### Representing a state

A state is very high dimensional, since a 50 by 50 ship has 2500 probabilities, plus the walls and the location. So before using any model, I had to decide how to turn a state into numbers. I tried three kinds of representations, going from the raw state down to a single number:

1. **The raw map.** The 2500 probabilities as they are, plus two smaller versions of them: the 11 by 11 window of probabilities around the LocatorBot (121 numbers), and PCA from the unsupervised learning lecture, which keeps only the 20 or 2 directions where the maps differ the most (the eigenvectors of X transpose X).
2. **Eleven summary numbers** that describe the probabilities compared to where the LocatorBot is, so they mean the same thing on every ship:

| Number | What it measures |
|---|---|
| Walking distance | The probability of every cell times its number of moves from the LocatorBot (the BFS distance map from project 1), added up. It is the average walk to the LostBot if the bot knew where it was. |
| Spread 50 and spread 90 | How many cells it takes to hold 50% and 90% of the probability, starting from the most likely cell. It measures how unsure the bot still is. |
| Biggest probability | The probability of the most likely cell. |
| Moves to the most likely cell | The BFS moves from the LocatorBot to the most likely cell. |
| Possible cells | Cells whose probability is not 0. |
| Zero cells | Open cells whose probability is 0. |
| Zero neighbors | The share of the LocatorBot's neighbors whose probability is 0. |
| Neighbor probability | The total probability of the LocatorBot's neighbors. |
| Probability within 5 moves | The total probability of the cells at most 5 moves away. |
| Warmth | The chance the next detection pings, from project 2. |

3. **Footprint islands**, a single number I came up with.

Every time a bot runs the detector and does not find the LostBot, its own cell drops to 0. After a no ping, its four neighbors also drop to 0, because the chance of a ping at distance 1 is exactly 1, so a no ping rules them out completely. These zero cells are the footprints the bot leaves behind. Cells the bot only walks through keep their probability, since the bot only learns something when it uses the detector. I group the zero cells that touch each other into islands with the BFS from project 1, which is the same idea as the connected components in DBSCAN from the unsupervised learning lecture. Since the number of islands grows the longer any search goes, I divide it by the number of zero cells, so the number is about the shape of the footprints and not the length of the search.

To make this easier to understand, I give a simple demonstration. Let's assume we are on a small ship with every cell open, and every detection gives no ping. In the drawings, 0 is a zero cell and . is a cell that still has probability.

1. My bot runs the detector in the middle cell and gets no ping. That cell and its four neighbors drop to 0, so there are 5 zero cells in 1 island.
2. It moves to the warmest neighbor on the right, which is part of the zero cells, and runs the detector again. Its three other neighbors drop to 0, so there are 8 zero cells, still in 1 island.
3. After one more step to the right, there are 11 zero cells in 1 island, so 1 / 11 = 0.09 islands per zero cell.

```
my bot after 3 detections
. . . . . . .
. . 0 0 0 . .
. 0 0 0 0 0 .
. . 0 0 0 . .
. . . . . . .
```

4. The baseline also starts with 5 zero cells in 1 island, but then it walks to the most likely cell, which after a no ping is far away. It does not use the detector on the way, so the cells it walks through keep their probability and its next detection leaves a new, separate island. After three detections it has 15 zero cells in 3 islands, so 3 / 15 = 0.2.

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

5. After a ping, only the cell the bot is on drops to 0. For my bot, this cell still touches the trail since it just came from a zero cell, but for the baseline it is a brand new island of one cell, which pushes its number even higher.

So my bot's footprints form one long trail, while the baseline's footprints are scattered islands.

### The model

To tell the states apart, I used logistic regression from the classification models lecture:

$$P(\text{the state is from my bot}) = \sigma(w_0 + w_1 x_1 + \dots + w_n x_n), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

Each input number gets a weight, the weighted sum is squashed between 0 and 1 by the sigmoid, and a state is labeled as my bot's when the result is at least 1/2. The weights start at 0, and gradient descent on the binary cross entropy loss adjusts them 2000 times with a step size of 0.5. Before training, every input is scaled with its training mean and standard deviation, so all the inputs are on the same scale and one step size works for all of them.

I report the accuracy on each bot's states separately, because 64% of the states are from my bot, so always guessing my bot would already get 64% of all the states right. Averaging the two accuracies makes guessing worth 50%.

### The results

Logistic regression on the footprint islands plus the 11 summary numbers, trained on ships 0 to 799, labels 93.9% of the baseline's test states and 97.6% of my bot's test states correctly, an average of 95.8%.

To see which representation actually matters, I compared all of them on the same states. This uses every fourth ship (200 training ships and 50 test ships), since the 2500 probabilities of every state from all 1000 ships did not fit in memory.

| Inputs | Baseline states right | My states right | Average |
|---|---|---|---|
| Footprint islands (1 number) | 90.2% | 95.7% | 92.9% |
| Summary (11 numbers) | 43.9% | 86.6% | 65.3% |
| Islands and summary (12 numbers) | 92.8% | 97.3% | 95.0% |
| 11 by 11 window (121 numbers) | 3.3% | 97.2% | 50.3% |
| Whole map (2500 numbers) | 68.7% | 43.7% | 56.2% |
| PCA of the whole map (20 numbers) | 2.5% | 96.6% | 49.6% |
| PCA of the whole map (2 numbers) | 0.0% | 100.0% | 50.0% |

Based on the table, the footprint islands alone get 92.9%, and the 11 summary numbers only add 2.1 points on top of it. However, the raw map and both smaller versions of it did not work. The window and PCA models almost always guess my bot, which is no better than guessing, and the whole map only gets 56.2%. The summary numbers alone get 65.3%, which is better than guessing, but mostly because they recognize my bot's states and not the baseline's (43.9%).

![Accuracy by detections](plots/accuracy_by_readings.png)

*This line plot shows the share of test states labeled correctly, by how many detections the bot has done so far.*

The accuracy also depends on how far into the search the state is. The first state of every search is exactly the same for both bots on all 1000 ships, since they start in the same cell with the same LostBot and the same detector seed, so no model can tell those apart. With only 1 or 2 detections so far, the model gets 68.5% of the baseline's states and 56.5% of my bot's states right. From the 6th detection on, it gets at least 94.6% of both bots' states right, since by then the footprints have had time to form.

### Structural differences

To answer directly, yes, there are three meaningful structural differences between the two bots:

1. **The footprints.** My bot's states have 0.104 islands per zero cell on average and the baseline's have 0.312, and the histogram below shows they barely overlap. This is also why the model puts a weight of -4.26 on this number, while the next biggest weight is only 0.76 (spread 90).
2. **How far the bot walks between detections.** 4.4 moves for my bot and 22.0 for the baseline. A single state does not store this, but the footprints are what it leaves behind.
3. **The probabilities themselves only differ a little.** My bot's are a bit more concentrated (90% of the probability is in 441 cells on average, compared to 537 for the baseline) since it uses the detector more often, but the walking distance to the LostBot is almost the same (25.8 compared to 24.0).

![Footprint islands](plots/islands.png)

*This histogram shows the footprint islands per zero cell of every state, for both bots.*

I think the probabilities look alike because both bots use the exact same Bayes update, so the probabilities mostly depend on where the LostBot is and how lucky the pings were, not on which bot ran the detector. The whole map probably does worse because the probability sits in a different place on every ship, so a weight on one cell means something different in every search, and with 2500 inputs and only 200 training ships, logistic regression fits the training ships instead of learning a rule. PCA keeps the directions where the maps differ the most, which is where the probability is and not which bot made it. The window does include part of the trail, but logistic regression only adds up the 121 numbers with weights, and a weighted sum cannot see whether the zero cells touch each other. The footprint islands work because they are about where the bot used the detector, which is the one thing that actually depends on the bot.

## Q2 - Predicting the Number of Moves

To answer the question directly, yes, on average. Given a state, my model predicts the number of moves my bot still needs with an average error of 74.0 moves on the states of 200 ships it never saw, compared to 100.7 for always guessing the training average and 137.0 for random guesses. For groups of similar states, the average it predicts is close to the real average.

### a) The features

I used two numbers, the walking distance and spread 90:

$$\text{walking distance} = \sum_{\text{open cells } c} P(c) \times \text{moves from the LocatorBot to } c$$

Spread 90 is the number of cells it takes to hold 90% of the probability. The idea is that the moves left are roughly the walk to the LostBot, plus extra moves for not knowing exactly where it is. The table below shows how strongly each summary number goes along with the moves left on the training states:

| Input | Correlation with moves left |
|---|---|
| Spread 90 | 0.651 |
| Warmth | -0.630 |
| Walking distance | 0.629 |
| Spread 50 | 0.628 |
| Moves to the most likely cell | 0.595 |
| Probability within 5 moves | -0.469 |
| Biggest probability | -0.425 |
| Zero cells | -0.379 |
| Possible cells | 0.369 |
| Zero neighbors | 0.292 |
| Neighbor probability | -0.288 |

Spread 90 is the strongest, and the walking distance is about as strong as the next ones. I picked these two because they measure two different things, how far away the probability is and how spread out it is. Warmth is almost as strong, but it mostly repeats the walking distance (their correlation is -0.922), and spread 50 mostly repeats spread 90 (0.977). I did not use the number of moves or detections so far, since they are not part of the state.

### b) The model

I used k means from the unsupervised learning lecture (and the clustering notes) to group states that look alike, and then predict the average moves left of each group. The question asks for the average number of moves, and a cluster's average is exactly that for the states in it. The steps are:

1. Scale both numbers with their training mean and standard deviation, so one move of walking distance and one cell of spread count the same.
2. Run k means on the 51,501 training states of my bot: start with k random states as the centers, put every state with its closest center, move every center to the average of its states, and repeat until no state changes cluster.
3. The prediction of each cluster is the average moves left of its training states.
4. A new state gets the prediction of its closest center.

To pick k, I used the elbow plot from the same lecture, on the training states only. Going from 1 to 4 clusters cuts the average distance to the centers from 1.27 to 0.41, but going from 4 all the way to 50 clusters only cuts it to 0.12, so I used 4 clusters. More clusters would not have helped much anyway, since the test error only goes from 74.0 with 4 clusters to 71.2 with 50.

![Elbow plot](plots/elbow.png)

*This line plot shows the average distance from every training state to its center, for each number of clusters.*

Now I'll provide an example to illustrate how a prediction works, using my bot's state after its 10th detection on test ship 850:

1. Its walking distance is 16.03 moves, and 379 cells hold 90% of the probability.
2. Scaled with the training means (25.74 and 440.44) and standard deviations (17.72 and 406.09), this is (-0.55, -0.15).
3. Its distances to the 4 scaled centers are 0.79, 0.51, 1.79 and 2.63, so cluster 2 is the closest.
4. The prediction is cluster 2's average, 142.6 moves. My bot actually needed 165.

### Better than random guesses, and generalizing

| Prediction | Average error (moves) |
|---|---|
| Random guess (the moves left of a random training state) | 137.0 |
| The average moves left of the training states | 100.7 |
| k means clusters, on the training states | 72.7 |
| k means clusters, on the test states | 74.0 |

The average error is the mean absolute error, and the first two and the last row are on the 12,777 test states of my bot. Based on the table, the model did learn something meaningful about the relationships in the data, since its error is 46% smaller than random guesses and 27% smaller than always guessing the average. It also generalizes well: on ships it never saw, its error is only 1.3 moves bigger than on the training ships.

| Cluster | Walking distance | Spread 90 | Training states | Prediction | Test states | Real test average |
|---|---|---|---|---|---|---|
| 1 | 10.24 | 86.5 | 23,097 | 61.2 | 5,665 | 63.3 |
| 2 | 25.11 | 389.1 | 10,844 | 142.6 | 2,779 | 139.3 |
| 3 | 37.02 | 926.5 | 8,541 | 236.7 | 2,051 | 220.7 |
| 4 | 55.51 | 948.2 | 9,019 | 271.1 | 2,282 | 274.7 |

![Clusters](plots/clusters.png)

*This bar chart shows each cluster's prediction next to the real average moves left of the test states in it.*

For three of the four clusters, the prediction is within 3.6 moves of the real average on the test states. Cluster 3 is the exception, and it is off by 16 moves.

The error can not get close to 0, because the same state can lead to very different searches. The LostBot could be in any cell the probabilities allow and the pings are random, so from one state my bot might need 20 moves or 400. The model can only predict the average, and the bar chart shows it does that well. I think these two numbers work because a search ends with a walk to the LostBot, and the more spread out the probability is, the more of the ship the bot has to check first. Cluster 3 is probably off by more because its states have a big spread, so they are mostly early in a search, where the moves left vary the most and the average depends more on which ships happened to be in training.

## Bonus - A Better Action?

To answer the question directly, yes, but only at the long walks. When my bot has no warmer neighbor and walks to the most likely cell, the model predicts that a different one of the 5 most likely cells needs fewer moves 74% of the time (1626 of 2186 long walks), and following it on the 200 test ships saved 41.9 moves per search. When the model is allowed to change every step, it predicts a different action 47% of the time (25,172 of 53,814), but following it made the bot much worse.

### How the model picks an action

This is one step of policy improvement from the MDP lecture: if U is the utility of following a policy, the best action in a state is the one with the best immediate result plus the expected U of where it leads. The question 2 model is U for my bot's policy, and since moves are a cost, the best action has the smallest total. For walking to cell x and running the detector there:

$$\text{predicted moves}(x) = \text{moves to } x + P(\text{ping at } x)\, U(\text{after a ping}) + P(\text{no ping at } x)\, U(\text{after no ping})$$

If the LostBot is in x, the search ends with no moves left. The chance of a ping is the warmth of x from project 2 minus the chance the LostBot is in x, the chance of no ping is 1 minus the warmth, and the state after each detection comes from the project 2 update. At every long walk, the model scores my bot's choice and the 5 most likely cells, and walks to the one with the smallest total.

Now I'll provide an example, from test ship 801 after the 141st detection:

1. My bot has no warmer neighbor, so it wants to walk to the most likely cell (4, 23), with probability 0.288. It is diagonally next to the LocatorBot, but a wall is in the way, so it is 26 moves away.
2. The second most likely cell (1, 25) has probability 0.185 and is only 3 moves away.
3. After a detection at either cell, the model predicts 61.2 more moves (cluster 1) unless the LostBot is found. So (4, 23) scores 26 + (1 - 0.288) x 61.2 = 69.6.
4. (1, 25) scores 3 + (1 - 0.185) x 61.2 = 52.9.
5. The other three cells score 59.0, 62.2 and 76.0, so the model walks to (1, 25).

It seems counter intuitive at first to skip the most likely cell, but the second most likely cell is almost as good and saves 23 moves of walking.

### How I verified it

A prediction is only a prediction, so I ran my normal bot and the model bot on the same 200 test ships, with the same starting cells, LostBot and detector seed, and compared them ship by ship. I also ran a version where the model picks after every detection, choosing between my bot's choice, the neighbors and the 5 most likely cells.

| | My bot | Model at long walks | Model at every step |
|---|---|---|---|
| Average moves | 285.5 | 243.6 | 372.6 |
| Average detections | 64.9 | 66.9 | 270.1 |
| Average cost (moves + 1/2 detections) | 317.9 | 277.1 | 507.6 |
| Moves saved per ship (standard error) | | 41.9 (8.6) | -87.1 (33.9) |
| Ships with fewer moves, more moves | | 125, 73 | 98, 102 |
| Average walk of my bot's choice, the model's choice | | 20.3, 17.3 | 10.5, 1.4 |

![Where the cost goes](plots/bonus_cost.png)

*This bar chart shows where the cost of my bot and both model bots goes on the 200 test ships.*

At the long walks, the model saved 41.9 moves per search, which is almost 5 standard errors away from 0, so it is not luck. It also used about the same number of detections, so it is cheaper with the project 2 cost as well (277.1 compared to 317.9). However, it is not better on every single search, only on 125 of the 200 ships. At every step, it used 87.1 more moves and about four times as many detections, which the bar chart shows as the much taller detection bar.

My bot always walks to the single most likely cell, no matter how far away it is. Near the end of a search, the top few cells often have similar probabilities, so a closer one is almost as good and saves a long walk. The model's long walks were 3 moves shorter on average (17.3 compared to 20.3), and with about 11 long walks per search, that is about 33 moves, which is most of the 41.9 saved. The model is not perfect though. It only has 4 different predictions, so sometimes a cell wins just because a detection there could move the state into a cluster with a smaller average. Then it walks to a farther cell instead (on test ship 800 it picked a cell 16 moves away over one 2 moves away for this reason), which is probably why it was worse on 73 ships.

The model at every step was not successful for two reasons:

- The model is the average for my bot's own policy, so it is only a fair estimate if the bot goes back to acting like my bot after the change. When the model picks every step, the bot never acts like my bot again, so the model is predicting for a different bot than the one that is running.
- With only 4 predictions, one step almost never changes the cluster, so every option gets nearly the same prediction after the detection and the cheapest option is to barely move. The model's choices averaged 1.4 moves, and since detections do not count as moves, the bot kept using the detector in the same area (270.1 detections per search), which ended up costing more moves too.
