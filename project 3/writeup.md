# Project 3: Learning from the Searches

Rahul Rajkumar (NetID: rr1437)

## 1. The data

I built Project 3 on top of my Project 2 code. `ship.py`, `search.py`, `detector.py` and `strategies.py` are copied from Project 2 without changes, and the searches run exactly the same way. The data comes from the type B (probabilistic) detector with alpha = 0.1, which is where my bot had its lowest average cost in Project 2 (309.3, against 885.7 for the baseline). The two bots are:

- **The baseline bot** (the bot suggested for this task): after every reading, it walks to the most likely cell and runs the detector there.
- **My bot** (warmer/colder): after every reading, it steps to the warmest neighbor, the one where a reading is most likely to ping. It only walks to the most likely cell when no neighbor is warmer than where it is.

I ran both bots on the same 1000 ships, all 50 by 50. On every ship, both bots start in the same cell, the lostbot is in the same cell and the detector uses the same random seed, so the only difference between the two searches is the bot. As a check, the new code gives exactly the same moves and detector uses as my Project 2 results on the first 25 ships, for both bots.

An episode is the sequence of states of one search, and a state is the ship's map, the probability of every cell and the locatorbot's position. I recorded a state right after every detector use, because the probabilities only change when the detector runs, and that is also when the bot decides where to go next. This gave 99,994 states: 35,716 from the baseline bot (35.7 per search) and 64,278 from my bot (64.3 per search). For every state I also saved the number of moves the bot still needed to find the lostbot, which is the label for Question 2.

Ships 0 to 799 are only used for training and ships 800 to 999 are only used for testing. I split by ship and not by state because two states from the same search are almost the same, so if one was in training and the other in testing, the test would partly be checking memory instead of learning.

## 2. Representing a state and the models

A state is very high dimensional: 2500 probabilities, which cells are open, and the position. I tried three kinds of representations, going from the raw state down to a single number.

**1. The raw map.** The 2500 probabilities as they are, and two smaller versions of them: PCA of the whole map (the eigenvectors of X transpose X from the Intro to Supervised Learning and Unsupervised Learning lectures), which keeps the 20 or 2 directions where the maps spread out the most, and the 11 by 11 window of probabilities around the locatorbot (121 numbers).

**2. Eleven summary numbers.** These describe the probabilities compared to where the locatorbot is, so they mean the same thing on every ship:

| Number | What it measures |
|---|---|
| Walking distance | The probability of every cell times its number of moves from the locatorbot (the BFS distance map from Project 1), added up. It is the average number of moves to walk to the lostbot if the bot knew where it was. |
| Spread 50 and spread 90 | How many cells it takes to hold 50% and 90% of the probability, starting from the most likely cell. It measures how unsure the bot still is. |
| Biggest probability | The probability of the most likely cell. |
| Moves to the most likely cell | The BFS moves from the locatorbot to the most likely cell. |
| Possible cells | Cells whose probability is not 0. |
| Zero cells | Open cells whose probability is 0. |
| Zero neighbors | The share of the locatorbot's neighbors whose probability is 0. |
| Neighbor probability | The total probability of the locatorbot's neighbors. |
| Probability within 5 moves | The total probability of the cells at most 5 moves away. |
| Warmth | The chance the next reading pings, from Project 2. |

**3. Footprint islands.** Every time a bot runs the detector and does not find the lostbot, its own cell drops to probability 0, and after a no ping its neighbors drop to 0 as well, since the chance of a ping at distance 1 is 1. These zero cells are the footprints the bot leaves behind. The idea of counting them comes from DBSCAN in the Unsupervised Learning lecture, which builds a proximity graph and counts its connected components. Here the graph is the open cells whose probability is 0, each connected to its open neighbors, and the BFS from Project 1 counts the groups (islands). So the number does not just grow with the length of the search, I divide the number of islands by the number of zero cells. For example, if every cell had 4 open neighbors and no reading pinged:

1. My bot reads at cell A. A and its 4 neighbors drop to 0: 5 zero cells in 1 island.
2. It steps to B, one of A's neighbors, and reads. B's 3 other neighbors drop to 0: 8 zero cells, still in 1 island.
3. It steps to C, one of B's neighbors, and reads: 11 zero cells in 1 island, so 1 / 11 = 0.09 islands per zero cell.
4. The baseline bot reads at A (5 zero cells), then walks 22 moves on average to the most likely cell and reads again. The cells it walked through were never read, so they keep their probability, and the new zero cells form a second island. After three readings it has 15 zero cells in 3 islands: 3 / 15 = 0.2.
5. After a ping, only the reading cell drops to 0. For the baseline bot this is a new island of 1 cell, which pushes its number up, while for my bot the cell still touches its trail.

So my bot's zero cells form one long trail, while the baseline bot's are scattered islands.

**The models.** For Question 1, I used logistic regression from the Classification Models lecture:

$$F(x) = \sigma(w_0 + w_1 x_1 + \dots + w_D x_D) = P(\text{the state is from my bot}), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

It is trained with gradient descent on the binary cross entropy loss (2000 steps with a step size of 0.5), and a state is labeled as my bot's when F(x) is at least 1/2. Before training, every input is scaled with its training mean and standard deviation, so all inputs are on the same scale and one step size works for all of them. For Question 2 and the bonus, I used k-means, which is explained in Section 4.

## 3. Question 1: Is there a meaningful difference between the two bots?

**Yes.** My bot's episodes are meaningfully shorter, and single states can also be told apart: logistic regression labels 95.8% of the states from the 200 test ships correctly. But the difference is not in the probabilities themselves. It is in the footprints the two bots leave behind.

**The episodes.** My bot needs about a third of the moves of the baseline bot (Table 1, Figure 1), and it needed fewer moves on 870 of the 1000 ships. It uses the detector more often, but it moves only 4.4 cells between two detector uses, while the baseline bot walks 22.0.

| | Baseline bot | My bot |
|---|---|---|
| Average moves | 809.2 | 285.0 |
| Median moves | 714 | 260 |
| Average detector uses | 36.7 | 65.3 |
| Moves between two detector uses | 22.0 | 4.4 |

*Table 1: The 1000 searches of each bot.*

![Figure 1](plots/moves_per_search.png)

*Figure 1: The number of moves of every search, for both bots on the same 1000 ships.*

**Single states.** Logistic regression on the footprint islands plus the 11 summary numbers, trained on ships 0 to 799, labels 93.9% of the baseline bot's test states and 97.6% of my bot's test states correctly. I report the two bots separately because 64% of the states are from my bot, so always guessing my bot would already get 64% of all states right. The average of the two accuracies is 95.8%, where guessing would get 50%.

To see which representation matters, I compared all of them on the same states (Table 2). This uses every fourth ship (200 training ships and 50 test ships), because the 2500 probabilities of every state from all 1000 ships did not fit in memory.

| Inputs | Baseline states right | My states right | Average |
|---|---|---|---|
| Footprint islands (1 number) | 90.2% | 95.7% | 92.9% |
| Summary (11 numbers) | 43.9% | 86.6% | 65.3% |
| Islands and summary (12 numbers) | 92.8% | 97.3% | 95.0% |
| 11 by 11 window (121 numbers) | 3.3% | 97.2% | 50.3% |
| Whole map (2500 numbers) | 68.7% | 43.7% | 56.2% |
| PCA of the whole map (20 numbers) | 2.5% | 96.6% | 49.6% |
| PCA of the whole map (2 numbers) | 0.0% | 100.0% | 50.0% |

*Table 2: Logistic regression with each representation, on the same states.*

The footprint islands alone get 92.9%, and the other 11 numbers only add 2.1 points. The raw map and the two smaller versions of it did not work: the window and PCA models almost always guess my bot, which is no better than guessing, and the whole map gets 56.2%.

The accuracy also depends on how far into the search the state is (Figure 3). The first state of every search is exactly the same for both bots, on all 1000 ships, since they start in the same cell with the same lostbot and the same detector seed, so no model can tell those apart. With only 1 or 2 detector uses so far, the model gets 68.5% of the baseline bot's states and 56.5% of mine right. From the 6th detector use on, it gets at least 94.6% of both bots' states right.

![Figure 3](plots/accuracy_by_readings.png)

*Figure 3: The share of test states labeled correctly, by the number of detector uses so far.*

**Structural differences.** Yes, there are three:

1. **The footprints.** My bot's states have 0.104 islands per zero cell on average and the baseline bot's have 0.312, and the two barely overlap (Figure 2). In the main model, the footprint islands have a weight of -4.26, while the next biggest weight is 0.76 (spread 90).
2. **How far the bot walks between readings.** 4.4 moves for my bot and 22.0 for the baseline bot. A single state does not show this directly, but the footprints are what it leaves behind.
3. **The probabilities themselves differ only a little.** My bot's states are a bit more concentrated (90% of the probability is in 441 cells on average, against 537 for the baseline bot), since it reads more often, but the walking distance is almost the same (25.8 against 24.0).

![Figure 2](plots/islands.png)

*Figure 2: Footprint islands per zero cell in every state, for both bots.*

**Why.** I think the probabilities look alike because both bots use the exact same Bayes update, so the probabilities mostly depend on where the lostbot is and how lucky the pings were, not on which bot ran the detector. The summary numbers only pick up that my bot's probabilities are a bit more concentrated. The whole map does worse because the place where the probability sits changes from ship to ship and from search to search, so a weight on one cell means something different in every search, and with 2500 inputs and 200 training ships, logistic regression fits the training ships instead of learning a rule. PCA keeps the directions where the maps differ the most, which is where the probability is, not which bot made it. The window around the locatorbot does include part of the trail, but logistic regression can only add up the 121 probabilities with weights, and whether the zero cells touch each other is not something a weighted sum can see. The footprint islands work because they are about where the bot ran the detector, which is the one thing that actually depends on the bot.

## 4. Question 2: Predicting the moves my bot needs

**Yes, on average.** From a state, my model predicts the moves my bot still needs with an average error of 74.0 moves on states from 200 ships it never saw, against 100.7 for always guessing the training average and 137.0 for random guesses. For groups of similar states, the average it predicts is close to the real average.

**a) The features.** I used two numbers: the walking distance and spread 90.

$$\text{walking distance} = \sum_{\text{open cells } c} P(c) \times \text{moves from the locatorbot to } c$$

The idea is that the moves left are roughly the walk to the lostbot plus extra moves for not knowing exactly where it is. Table 3 shows how strongly each summary number goes along with the moves left on the training states. Spread 90 is the strongest (0.651), and the walking distance (0.629) is about as strong as the next ones. I picked these two because they measure two different things, how far away the probability is and how spread out it is. Warmth is almost as strong (-0.630), but it mostly repeats the walking distance (their correlation is -0.922), and spread 50 mostly repeats spread 90 (0.977). I did not use the number of moves or detector uses so far, since they are not part of the state.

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

*Table 3: Correlation between each summary number and the moves left, over my bot's training states.*

**b) The model: k-means cluster averages.** I used k-means from the Unsupervised Learning lecture (and the Clustering notes) to group states that look alike, and predict the average moves left of each group. The question asks for the average number of moves, and a cluster's average is exactly that for the states in it. The steps are:

1. Scale both numbers with their training mean and standard deviation, so one move of walking distance does not count the same as one cell of spread. This is like the Intro to ML lecture, where the distance between two colors can weight each part differently.
2. Run k-means on the 51,501 training states of my bot: start with k random states as the centers, put every state with its closest center, move every center to the average of its states, and repeat until no state changes cluster.
3. The prediction for each cluster is the average moves left of its training states.
4. A new state gets the prediction of its closest center.

To pick k, I used the elbow plot from the same lecture (Figure 4), on the training states only. Going from 1 to 4 clusters cuts the average distance to the centers from 1.27 to 0.41, but going from 4 all the way to 50 clusters only cuts it to 0.12, so I used 4 clusters. More clusters would not have helped much anyway: the test error only goes from 74.0 with 4 clusters to 71.2 with 50.

![Figure 4](plots/elbow.png)

*Figure 4: The elbow plot, the average distance from every training state to its center for each number of clusters.*

As an example, take my bot's state after its 10th detector use on test ship 850:

1. Its walking distance is 16.03 moves and 379 cells hold 90% of the probability.
2. Scaled with the training means (25.74 and 440.44) and standard deviations (17.72 and 406.09), this is (-0.55, -0.15).
3. Its distances to the 4 scaled centers are 0.79, 0.51, 1.79 and 2.63, so cluster 2 is the closest.
4. The prediction is cluster 2's average, 142.6 moves. My bot actually needed 165.

**The results.** Table 4 compares the model to random guesses, and Table 5 and Figure 5 compare every cluster's prediction to the real average on the test states.

| Prediction | Average error (moves) |
|---|---|
| Random guess (the moves left of a random training state) | 137.0 |
| The average moves left of the training states | 100.7 |
| k-means clusters, on the training states | 72.7 |
| k-means clusters, on the test states | 74.0 |

*Table 4: Mean absolute error of each prediction. The first two and the last are on the 12,777 test states of my bot.*

| Cluster | Walking distance | Spread 90 | Training states | Prediction | Test states | Real test average |
|---|---|---|---|---|---|---|
| 1 | 10.24 | 86.5 | 23,097 | 61.2 | 5,665 | 63.3 |
| 2 | 25.11 | 389.1 | 10,844 | 142.6 | 2,779 | 139.3 |
| 3 | 37.02 | 926.5 | 8,541 | 236.7 | 2,051 | 220.7 |
| 4 | 55.51 | 948.2 | 9,019 | 271.1 | 2,282 | 274.7 |

*Table 5: The 4 clusters, with their centers in the original units.*

![Figure 5](plots/clusters.png)

*Figure 5: Each cluster's prediction and the real average moves left of the test states in it.*

The model did learn something meaningful: its error is 46% smaller than random guesses and 27% smaller than always guessing the average. It also generalizes well: on ships it never saw, its error is only 1.3 moves bigger than on the training ships (74.0 against 72.7), and for three of the four clusters the prediction is within 3.6 moves of the real average on the test states.

**Why.** The error can not get close to 0, because the same state can lead to very different searches: the lostbot could be in any cell the probabilities allow and the pings are random, so from one state my bot might need 20 moves or 400. The model can only predict the average, and Table 5 shows it does that well. I think these two numbers work because a search ends with a walk to the lostbot, and the more spread out the probability is, the more of the ship the bot has to check first. Cluster 3 is off by more (16 moves). Its states have a big spread, so they are mostly early in a search, where the moves left vary the most and its average depends more on which ships happened to be in training.

## 5. Bonus: Would a different action be better?

**Yes, but only at the long walks.** When my bot has no warmer neighbor and walks to the most likely cell, the model predicts that a different one of the 5 most likely cells needs fewer moves 74% of the time (1626 of 2186 long walks), and following it on the 200 test ships saved 41.9 moves per search. When the model is allowed to change every step, it predicts a different action 47% of the time (25,172 of 53,814), but following it made the bot much worse.

**How the model picks an action.** This is one step of policy improvement from the MDP lecture and notes: if U is the utility of following a policy, the best action in a state is the one with the best immediate result plus the expected U of where it leads. Here, the Question 2 model is U for my bot's policy, and moves are a cost, so the best action has the smallest total. For walking to cell x and running the detector there:

$$\text{predicted moves}(x) = \text{moves to } x + P(\text{ping at } x)\, U(\text{after a ping}) + P(\text{no ping at } x)\, U(\text{after no ping})$$

If the lostbot is in x, the search ends with no moves left. The chance of a ping is the warmth of x from Project 2 minus the chance the lostbot is in x, the chance of no ping is 1 minus the warmth, and the state after each reading comes from the Project 2 update. At every long walk, the model scores my bot's choice and the 5 most likely cells, and walks to the one with the smallest total. For example, on test ship 801 after the 141st detector use:

1. My bot has no warmer neighbor, so it wants to walk to the most likely cell (4, 23), with probability 0.288. It is diagonally next to the locatorbot, but a wall is in the way, so it is 26 moves away.
2. The second most likely cell (1, 25) has probability 0.185 and is only 3 moves away.
3. After a reading at either cell, the model predicts 61.2 more moves (cluster 1) unless the lostbot is found. So (4, 23) scores 26 + (1 - 0.288) x 61.2 = 69.6.
4. (1, 25) scores 3 + (1 - 0.185) x 61.2 = 52.9.
5. The other three cells score 59.0, 62.2 and 76.0, so the model walks to (1, 25).

**How I verified it.** A prediction is only a prediction, so I ran my normal bot and the model bot on the same 200 test ships, with the same starting cells, lostbot and detector seed, and compared them ship by ship (Table 6). I also ran a version where the model picks after every detector use, choosing between my bot's choice, the neighbors and the 5 most likely cells.

| | My bot | Model at long walks | Model at every step |
|---|---|---|---|
| Average moves | 285.5 | 243.6 | 372.6 |
| Average detector uses | 64.9 | 66.9 | 270.1 |
| Average cost (moves + 1/2 detector uses) | 317.9 | 277.1 | 507.6 |
| Moves saved per ship (standard error) | | 41.9 (8.6) | -87.1 (33.9) |
| Ships with fewer moves, more moves | | 125, 73 | 98, 102 |
| Average walk of my bot's choice, the model's choice | | 20.3, 17.3 | 10.5, 1.4 |

*Table 6: My bot and the two model bots on the same 200 test ships.*

At the long walks, the model saved 41.9 moves per search, which is almost 5 standard errors away from 0, so it is not luck. It also used about the same number of detector uses, so it is better with the Project 2 cost as well (277.1 against 317.9). At every step, it used 87.1 more moves and four times as many detector uses.

**Why.** My bot always walks to the single most likely cell, no matter how far away it is. Near the end of a search, the top few cells often have similar probabilities, so a closer one is almost as good and saves a long walk. The model's long walks were 3 moves shorter on average (17.3 against 20.3), and with about 11 long walks per search, that is about 33 moves, most of the 41.9 saved. The model is not perfect, though. It only has 4 different predictions, so sometimes a cell wins just because a reading there could move the state into a cluster with a smaller average. Then it walks to a farther cell instead (on test ship 800 it picked a cell 16 moves away over one 2 moves away for this reason), which is probably why it was worse on 73 ships.

It fails at every step for two reasons. First, the model is the average for my bot's own policy, so it is only a fair estimate if the bot goes back to acting like my bot after the change. When the model picks every step, the bot never acts like my bot again, so the model is predicting for a different bot than the one that is running. Second, with only 4 predictions, one step almost never changes the cluster, so every option gets nearly the same prediction after the reading and the cheapest option is to barely move. The model's choices averaged 1.4 moves, and since detector uses do not count as moves, the bot kept reading in the same area (270.1 detector uses per search), which ended up costing more moves too.
