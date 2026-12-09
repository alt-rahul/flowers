import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, state_features
from simulation import D, SEED, run_episode, setup_trial

# this file runs the project bot and my bot on the same 1000 ships and saves every state and every search. the pool
# runs one ship on each core at the same time like in project 2. ship i always uses seed i for the ship and the
# starting cells and seed 67 + i for the detector, so both bots get the same ship, starting cells and lostbot

SHIPS = 1000
MAP_EVERY = 4   # the whole probability arrays are only saved for every fourth ship, all of them take too much memory

STATE_COLUMNS = ["ship", "bot", "row", "col", "moves_so_far", "readings_so_far", "moves_left"] + FEATURE_NAMES
EPISODE_COLUMNS = ["ship", "bot", "moves", "readings"]


# runs both bots on one ship and returns three lists, the rows for states.csv, the rows for episodes.csv and the
# probability arrays of every state if the ship is one of the saved ones
def run_ship(trial):
    ship, bot_start, lost = setup_trial(D, trial)
    state_rows = []
    episode_rows = []
    maps = []
    for bot in ["baseline", "mine"]:
        states, moves, readings = run_episode(ship, bot_start, lost, bot, SEED + trial)
        episode_rows.append([trial, bot, moves, readings])
        for prob, position, moves_so_far, readings_so_far in states:
            row = [trial, bot, position[0], position[1], moves_so_far, readings_so_far, moves - moves_so_far]
            for value in state_features(ship, prob, position):
                row.append(round(float(value), 6))
            state_rows.append(row)
            if trial % MAP_EVERY == 0:
                maps.append(prob.astype(np.float32))
    return state_rows, episode_rows, maps


# runs every ship with the pool, saves states.csv and episodes.csv in the results folder and maps.npy in the data folder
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
        for prob in one_ship[2]:
            maps.append(prob)
    pd.DataFrame(state_rows, columns=STATE_COLUMNS).to_csv("results/states.csv", index=False)
    pd.DataFrame(episode_rows, columns=EPISODE_COLUMNS).to_csv("results/episodes.csv", index=False)
    os.makedirs("data", exist_ok=True)
    np.save("data/maps.npy", np.array(maps))
    print(f"Saved {len(state_rows)} states and {len(maps)} probability arrays")


if __name__ == "__main__":
    main()
