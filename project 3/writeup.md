Rahul Rajkumar. NetID: rr1437

# Learning From the Searches

## Introduction

Before I answer each question, I will provide a brief overview of how I built this project. It reuses the ship, the BFS, the type B detector and both strategies from project 2 without changes, with alpha = 0.1, where my strategy had its lowest cost. The two bots are:

- The baseline bot (the bot suggested for this task) walks to the most likely cell after every detection.
- My bot (warmer or colder) moves to the warmest adjacent cell after every detection. If no adjacent cell is warmer, it walks to the most likely cell like the baseline. I call these the long walks.

Both bots search the same 1000 ships of size 50 by 50, with the same start, LostBot and detector seed, so any difference comes from the bot. A state is the map, the probability of every cell and the location of the LocatorBot, recorded right after every detection, since that is when the probabilities change. This gives 99,994 states (35,716 from the baseline and 64,278 from my bot), each with the moves the bot still needed to find the LostBot.

Ships 0 to 799 are for training and ships 800 to 999 only for testing, split by ship since two states from one search are almost the same. To pick a setting, I trained on ships 0 to 599 and checked on ships 600 to 799. Instead of using many inputs, I answered each question with one small number, then used a neural network to check if it could do better on its own. I only used numpy and PyTorch and wrote every model myself.

## Q1 - Telling the Bots Apart

To answer the question directly, yes, there is a meaningful difference between the episodes, and a single state can be told apart too, with 91.3% of the test states labeled correctly by one number. The structural difference is not in where the probability is, but in the shape of the footprints each bot leaves on the map.

My bot averages 285.0 moves per search compared to 809.2 for the baseline, and 65.3 detections compared to 36.7. However, it is not better on every search, only on 870 of the 1000 ships. To describe how each bot moves, I treated every decision after a detection as a coin flip from the intro to ML lecture, a short step or a long walk. The maximum likelihood estimate of the chance of a long walk is long walks divided by decisions, like the S S F S S S F F example giving 5/8. The baseline takes a long walk 75.1% of the time (26,071 of 34,716 decisions) and my bot only 15.4% (9,728 of 63,278).

A single state has 2500 probabilities, and the probability sits somewhere different on every ship. So I lined up every state with the LocatorBot at the center, marked every ruled out cell (an open cell with probability 0) as 1 and every other cell as 0, and averaged the 11 by 11 window over each bot's training states. This is the same idea as averaging colors as vectors in the intro to ML lecture, and it turns thousands of states into one picture per bot.

![Average footprints](plots/footprints.png)

*This picture shows, for each bot, how often each cell around the LocatorBot is ruled out, averaged over the training states of every fourth ship.*

Based on the picture, the LocatorBot's own cell is always ruled out. Its four neighbors are ruled out in about 50% of my bot's states and 37% of the baseline's, and cells 2 away in about 20% and 8%, while 5 cells away the pictures look alike. A no ping rules out the bot's cell and its four neighbors, since a ping at distance 1 is certain, so each detection leaves a cross. My bot's crosses overlap into one trail, while the baseline's are far apart. This led me to one number, the edge share:

$$\text{edge share} = \frac{\text{sides of ruled out cells that touch a possible cell}}{\text{number of ruled out cells}}$$

Now I'll provide an example on a ship with every cell open, where every detection gives no ping:

1. The bot runs the detector at (5, 5). That cell and its 4 neighbors are ruled out. The center touches no possible cell, and each of the 4 arms touches 3 possible cells, so the edge share is 12 / 5 = 2.4.
2. The baseline then walks far away and leaves a second cross that does not touch the first. That gives 24 edges for 10 ruled out cells, so its edge share stays at 2.4.
3. My bot instead steps to (5, 6) and leaves a cross that overlaps the first. Now there are 8 ruled out cells but only 14 edges, since the middle cells touch each other instead of possible cells, so the edge share drops to 14 / 8 = 1.75.
4. After a third step to (5, 7) there are 11 ruled out cells and 16 edges, so 1.45. Every new cross in a trail adds 3 ruled out cells but only about 2 edges, so the longer the trail, the closer the edge share gets to 2 / 3.

Over all states, the average edge share is 0.92 for the baseline and 0.50 for my bot, both lower than in the example since walls hide some edges.

For the first model, I followed the soft classification in 1D notes, where a single cutoff labels everything on one side as one class. I tried every cutoff from 0.01 to 3 on the training states and the best was 0.67, so a state is labeled as my bot's when its edge share is below 0.67. I report the accuracy on each bot's states separately, since 64% of the states are my bot's, and their average makes guessing worth 50%.

To check whether this number is a good choice or just my guess, I used a small convolutional neural network (CNN) from the intro to CNNs lecture and the class MNIST CNN notebook. It takes two 50 by 50 maps of the ship. The first has a 1 on every ruled out cell, and the second has a 1 on every possible cell. A filter is a 3 by 3 grid of weights for each map. The CNN places it on every cell in turn, multiplies each weight by the map value under it, adds them up with a bias, and applies a ReLU, which turns negative results into 0. Like the class notebook, it trains with Adam on random batches. The class notebook then flattens the filter outputs, but I average each filter over the whole map instead, since the edge share is itself an average. The averages go into a sigmoid that gives the chance a state is my bot's, trained on the log loss from the logistic regression notes. The full maps of all ships did not fit in memory, so the CNN only uses every fourth ship.

First, I built the CNN by hand to show that it can compute the edge share exactly. It needs two filters and one output:

1. Filter 1 has a weight of 4 on the center of the ruled out map, 1 on the four neighbors of the possible map, and a bias of -4. On a ruled out cell, it gives 4 + (possible neighbors) - 4, which is that cell's number of edges. On any other cell, it gives at most 0 + 4 - 4 = 0. So its average over the map is the number of edges divided by 2500.
2. Filter 2 has a weight of 1 on the center of the ruled out map, so it gives 1 on every ruled out cell, and its average is the number of ruled out cells divided by 2500.
3. The output is the sigmoid of -1000 times the first average plus 1000 times 0.67 times the second. A sigmoid is above 1/2 exactly when its input is above 0, so the CNN says my bot when the first average is below 0.67 times the second. The 1000 only makes the sigmoid steep, so it acts like a hard cutoff.

The two 2500s cancel, so the CNN is checking exactly the edge share:

$$\frac{\text{edges} / 2500}{\text{ruled out cells} / 2500} = \frac{\text{edges}}{\text{ruled out cells}} = \text{edge share}$$

Now I'll provide an example, using the single cross from the first example:

1. The center cell is ruled out, and all 4 of its neighbors are ruled out too, so filter 1 gives 4 + 0 - 4 = 0.
2. Each of the 4 arms is ruled out and has 3 possible neighbors, so filter 1 gives 4 + 3 - 4 = 3 at each, 12 in total.
3. Filter 2 gives 1 on each of the 5 ruled out cells, 5 in total.
4. The CNN compares 12 to 0.67 times 5, which is 3.35. Since 12 is not below 3.35, it says baseline, the same as the edge share of 12 / 5 = 2.4 being above 0.67.

This also shows why one filter is not enough. One filter gives one average, and the output can only put a cutoff on it, but the edge share divides one count by another. For example, a long search has many edges just because it has many ruled out cells. In a quick test, a trained CNN with one filter labeled every state as my bot's.

Then I trained the same two filter CNN from random weights instead of mine:

1. Where training ends up depends on the random start, so I trained it from 5 different random starts, the random restarts from the local search notes.
2. I scored each start on ships 600 to 799, not on the test ships. They got 77.8%, 89.4%, 50.0%, 77.8% and 83.9%.
3. The 50.0% start got stuck labeling every state as my bot's, which gets 0% of the baseline's states and 100% of mine.
4. I kept the 89.4% start and only then ran it on the test ships.

| Model | Test states | Baseline states right | My states right | Average |
|---|---|---|---|---|
| Edge share below 0.67 | All 200 test ships (19,717) | 92.6% | 89.9% | 91.3% |
| Edge share below 0.67 | Every fourth test ship (4,631) | 94.1% | 90.9% | 92.5% |
| Hand built CNN | Every fourth test ship (4,631) | 94.0% | 90.9% | 92.5% |
| Trained CNN, best of 5 starts | Every fourth test ship (4,631) | 86.5% | 98.9% | 92.7% |

Based on the table, one number labels 91.3% of the test states correctly, compared to 50% for guessing. The hand built CNN agrees with the cutoff on every state except one whose edge share is exactly 0.67, because of rounding. The trained CNN got 92.7%, almost the same as the edge share, without ever being told about edges. However, it is more lopsided, with 98.9% of my states right but only 86.5% of the baseline's.

![CNN filters](plots/cnn_filters.png)

*This picture shows the weights of the two filters, with the hand built CNN on the top row and the trained CNN on the bottom row. Each filter has one 3 by 3 grid for the ruled out map and one for the possible map.*

The trained filters are not the same as mine, but they measure the same thing from the other side:

1. Its second filter is mostly a plus shape on the ruled out map, so like my filter 2, it counts ruled out cells.
2. Its first filter has positive weights around the center of the ruled out map, large negative weights on the center and the plus of the possible map, and a bias of -4.8. So it only gives a large value where the cells around the center are ruled out and none of the center and its plus is possible, which is the inside of a trail instead of its edge.
3. A trail has a lot of inside and little edge, and a lone cross is the opposite, so counting the inside works as well as counting the edges.

To answer directly, yes, there are two meaningful structural differences between the bots:

1. How they move. My bot takes a long walk 15.4% of the time and the baseline 75.1%, which is why my bot needs about a third of the moves.
2. The footprints they leave. My bot's ruled out cells form connected trails, and the baseline's form separate crosses. The edge share and the CNN can both see this in a single state.

However, the first state of every search is the same for both bots, so no model can tell those apart. I think the footprints work because they are the only part of a state that records where the bot used the detector. Both bots update the probabilities the same way, so where the probability sits mostly depends on where the LostBot is and on the pings, not on the bot. I think some CNN starts get stuck because a filter that gives 0 everywhere after the ReLU gets no gradient, so it never changes, and with only 2 filters, losing one is enough to fail.

## Q2 - Predicting the Number of Moves

To answer the question directly, yes, on average. From one number, the biggest probability on the map, my model predicts the moves my bot still needs with an average error of 72.5 moves on 200 ships it never saw. Always guessing the training average is off by 100.7 moves, and random guesses by 137.4.

For the feature, I used the biggest probability on the map, since it says how sure the map is about where the LostBot is. It is around 0.001 early in a search and can be above 0.2 near the end. I did not use the moves or detections so far, since they are not part of the state.

For the model, I used a lookup table, like binning the colors in the clustering ft. Luna notes:

1. Sort my bot's training states by their biggest probability.
2. Cut them into groups of the same size.
3. Each group predicts the average moves left of its training states, since the question asks for the average (intro to ML lecture).
4. A new state gets the prediction of the group its biggest probability falls in.

The number of groups matters. With too few, each group mixes very different states, and with too many, each group is so small that its average is mostly noise, like the training and test loss curves in the intro to supervised learning lecture. On ships 600 to 799, the error went from 73.5 with 2 groups down to 66.6 with 50 and 100 groups, then up to 66.9 with 200, so I used 50 groups of about 1,030 training states. Now I'll provide an example of how one state is looked up:

1. Let's assume the map's biggest probability is 0.0019.
2. Group 10 holds the training states with a biggest probability from 0.001858 to 0.00205, so the state falls in group 10.
3. The prediction is the average moves left of those 1,024 training states, 235.7 moves.
4. The 282 test states in the same group needed 238.6 moves on average, so for this group the prediction is off by 2.9.

I also turned the table into a neural network with one hidden layer (intro to NNs lecture). A sigmoid is an S shaped curve that goes from 0 to 1, and a steep one looks like a single step of a staircase. The quadratic sigmoid experiment notes build a curve by adding up scaled sigmoids:

$$F(x) = a\,\sigma(bx + c) + d\,\sigma(ex + f) + g$$

The table is a staircase with 50 levels, so it has 49 steps, and each step can be one sigmoid. I built the network like this:

1. The input is the log of the biggest probability, which spreads the groups out more evenly.
2. The hidden layer has 49 sigmoids, one for each boundary between two neighboring groups. Each one is close to 0 below its boundary and close to 1 above it.
3. The output adds the first group's average and each sigmoid times the jump between the averages on its two sides.
4. For a state in group 10, the first 9 sigmoids are about 1 and the rest about 0, so the output is the first average plus the first 9 jumps, which is the group 10 average.

So the network starts out as the table. I then trained it with Adam on the mean squared error for 300 steps, and also trained the same network from random weights for 3000 steps, to see if training could find something better than the table.

| Prediction | Train error (moves) | Test error (moves) |
|---|---|---|
| Random guess (the moves left of a random training state) | 138.6 | 137.4 |
| Average moves left of the training states | 102.2 | 100.7 |
| **Lookup table with 50 groups (my model)** | **70.8** | **72.5** |
| Network made from the table, no training | 70.7 | 72.5 |
| Network made from the table, after 300 steps | 70.7 | 72.5 |
| Same network from a random start, after 3000 steps | 70.7 | 72.5 |

Based on the table, the model did learn something meaningful, since its error is 47% smaller than random guesses and 28% smaller than guessing the average. It also generalizes well, since its training error is 70.8, only 1.7 moves less than on ships it never saw. However, the network did not beat the table. It starts at the table's error, training does not lower it, and from random weights it needs 3000 steps to end up in the same place.

![Table and network](plots/q2_curve.png)

*This line plot shows, for each group, the table's prediction, the network made from it, and the real average moves left of the test states, against the biggest probability on a log scale.*

The prediction is within 10 moves of the real test average in 35 of the 50 groups, and the biggest gap is 22.6 moves, in group 7 (268.6 predicted and 246.0 real). The error cannot get close to 0, because two searches can have the same map with the LostBot in different cells, and the pings are random, so a model can only predict the average. I think one number works because a search ends once the map is sure about one cell, so how sure the map is says how far along the search is. I think the network does not help because with one input, the table already gives the average of every small range, and the error that is left is the randomness of the search itself.

## Bonus - A Better Action?

To answer the question directly, yes. At almost every long walk, my model predicts that a short step to the warmest neighbor would need fewer moves than walking to the most likely cell. When I tested this, the step really did need about 14 fewer moves. At every other detection, the model agrees with what my bot already does.

The question 2 model only looks at a state, not at an action. To compare actions, I used the question from the intro to ML lecture, "In state x, you can take action a or b, can we solve an MDP from just observations?". I split every group of the lookup table into two by what my bot did right after the state:

1. A step, when it moved to a cell next to it.
2. A walk, when it moved further.

Now every group has two averages, the moves left after a step and after a walk. If the walk average is higher, the model predicts that a step is better in that group. Now I'll provide an example, using group 25 of the table:

1. Its states have a biggest probability between 0.0084 and 0.0094.
2. My bot stepped after 879 of its training states, and they had 131.1 moves left on average.
3. It walked after 149 of them, and they had 134.1 moves left on average.
4. So in this group, the model predicts that a walk needs 3.0 more moves than a step.

In 49 of the 50 groups, the states followed by a walk had more moves left, by up to 104.7 moves. So whenever my bot walks, the model predicts that a step would have been better. On the 200 test ships, my bot made 1924 long walks, and the model prefers a step at 1871 of them. At my bot's 10653 steps, it prefers a walk only 222 times.

However, the model only watched my bot, so its prediction could be wrong. The intervene notes show that seeing something happen is not the same as forcing it: seeing that X3 is false also tells us about X1, but forcing X3 to be false does not. Here, my bot only walks when no neighbor is warmer, which means it is stuck somewhere the LostBot is not. So the states before a walk might just be worse states, and they might need more moves because of where the bot is stuck, not because of the walk.

To verify it, I forced the action with a fair coin, so that being stuck no longer decides whether the bot walks, which is the forcing from the intervene notes:

1. In every test search, I picked up to 10 random detections where my bot steps and up to 10 where it walks.
2. For each one, I ran the search again with the same ship, start, LostBot and detector seed, so everything up to that detection is the same.
3. At the picked detection, the coin chose the action, a step to the warmest neighbor or a walk to the most likely cell.
4. After that, my bot took over again, and I counted the moves until it found the LostBot.

As a check, when the coin picked the same action as my bot, the search matched the original in 1714 of 1741 runs. The other 27 are detections where the most likely cell happened to be next door, so my bot's walk counted as a step.

| | Where my bot steps | Where my bot walks |
|---|---|---|
| Coin searches | 1984 | 1530 |
| Model says, walk minus step | 17.9 | 14.5 |
| Moves left after a forced walk | 148.8 (986 searches) | 131.7 (743 searches) |
| Moves left after a forced step | 124.8 (998 searches) | 117.4 (787 searches) |
| Measured walk minus step (standard error) | 23.9 (5.7) | 14.2 (6.0) |

The standard error says how much a measured average would change with different random searches, so a difference more than 2 standard errors from 0 is unlikely to be luck. Based on the table, the model's prediction held up. Where my bot walks, forcing a step instead saved 14.2 moves, which is 2.4 standard errors away from 0 and almost exactly the 14.5 the model predicted. Where my bot steps, stepping was also better than walking, by 23.9 moves, so my bot already picks the better action there. However, this only changes one decision. After a forced step, the bot is often still stuck and walks at the next detection anyway, so I did not test a bot that never walks.

I think a step beats a long walk because the walk spends about 20 moves before the next detection, while a step gets a new detection after 1 move. With alpha = 0.1, a detection still says a lot about cells 10 or 20 moves away, so the bot can learn where to go before it walks there. I also think the worse states problem turned out to be small because the biggest probability already says how far along the search is. So within one group, the states where my bot walks are not worse than the states where it steps (117.4 compared to 124.8 moves left after the same forced step). The next thing I would test is a version of my bot that never takes a long walk, over whole searches.
