import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from features import biggest_probability, edge_share, two_maps
from simulation import D, SEED, run_episode, setup_trial

# this file runs the baseline bot and my bot on the same 1000 ships with the pool. it saves the states file and the
# episodes file in the results folder. it also saves the maps file in the data folder. ship i uses seed i to make the
# ship and pick the starting cells. the detector uses seed 67 + i

SHIPS = 1000
MAP_EVERY = 4   # the maps are only saved for every fourth ship since saving all of them takes too much memory

STATE_COLUMNS = ["ship", "bot", "row", "col", "moves_so_far", "readings_so_far", "moves_left", "edge_share",
                 "biggest_prob"]
EPISODE_COLUMNS = ["ship", "bot", "moves", "readings"]


# takes a ship number and runs both bots on that ship. returns the rows for the states file and the rows for the
# episodes file. also returns the two maps of every state when the ship number is a multiple of 4
def run_ship(trial):
    ship, bot_start, lost = setup_trial(D, trial)
    state_rows = []
    episode_rows = []
    maps = []
    for bot in ["baseline", "mine"]:
        states, moves, readings = run_episode(ship, bot_start, lost, bot, SEED + trial)
        episode_rows.append([trial, bot, moves, readings])
        for prob, position, moves_so_far, readings_so_far in states:
            state_rows.append([trial, bot, position[0], position[1], moves_so_far, readings_so_far,
                               moves - moves_so_far, round(edge_share(ship, prob), 6),
                               round(biggest_probability(prob), 6)])
            if trial % MAP_EVERY == 0:
                maps.append(two_maps(ship, prob))
    return state_rows, episode_rows, maps


# runs every ship with the pool and joins the lists of all the ships. saves the states file and the episodes file in the
# results folder. also saves the maps file in the data folder
def main():
    print(f"Running {SHIPS} ships")
    with Pool() as pool:
        results = pool.map(run_ship, range(SHIPS))
    state_rows = []
    episode_rows = []
    maps = []
    for one_ship in results:
        for row in one_ship[0]:
            state_rows.append(row)
        for row in one_ship[1]:
            episode_rows.append(row)
        for one_state in one_ship[2]:
            maps.append(one_state)
    pd.DataFrame(state_rows, columns=STATE_COLUMNS).to_csv("results/states.csv", index=False)
    pd.DataFrame(episode_rows, columns=EPISODE_COLUMNS).to_csv("results/episodes.csv", index=False)
    os.makedirs("data", exist_ok=True)
    np.save("data/maps.npy", np.array(maps))
    print(f"Saved {len(state_rows)} states and {len(maps)} pairs of maps")


if __name__ == "__main__":
    main()
