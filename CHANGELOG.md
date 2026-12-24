# Changelog

Version 1.0.0 is the one described in the [SoftwareX article](https://doi.org/10.1016/j.softx.2025.102387) and stays available as the [v1.0.0 release](https://github.com/betanddontcare/iREbikeLANCE/releases/tag/v1.0.0).

## 2.0.0 - unreleased

A new simulator next to the learning environment from the article, which stays available as the “Article mode”.

### New

- **Simulator** (`backend/simulator`) in continuous time: all stations, real durations of trips, bikes next to full racks as in Warsaw, any period from a day to months, trucks with capacity, working hours, distances and
  costs. The cleaned Warsaw data are in one 12 MB file, so nothing has to be unpacked.
- **Demand model** with the people who found no bike, and random days drawn from it.
- **Validation report** (`docs/VALIDATION.md`), which also explains the anomaly of 10-11 October 2023 and separates the operator's relocations from the trips of users.
- **Strategies** for trucks: a planner that knows what a bike is worth at every station and hour, a simple rule, random moves, the recorded operator, agents and own strategies from one file.
- **Agents for trucks** (PPO, A2C, DQN), trained in the background and tested on days they have not seen. Two trained ones are included.
- **Scenarios**: demand, weather, new and closed stations, events, bikes, racks and trucks, always with 95% confidence intervals and compared on the same people.
- **New pages**: scenarios with one or two animated maps, sweeps that show how many trucks pay off, and agents.
- **Reports**, a command line (`python -m simulator`) and a web interface for programs.
- **Other cities**: import of published trips, readings and weather, and a recorder of public GBFS feeds.
- **Docker**, automatic tests on GitHub and a citation file.

### Article mode: different results than in version 1.0.0

Errors in the simulation, the rewards and the tests were corrected. Compare only results of the same version. Every training saves the version it was made with.

- **Training days:** every episode is a day drawn at random from the training period. Before, every episode was its first day.
- **Test days:** the comparison covers every day of the Testing Period selected in the form, including its last day. Before, it was always 16 November 2023 only.
- **Tested agent:** it is tested on whole days, like the other strategies, with observations normalized as in the training and with the stations, bikes and rewards from its training.
- **Stations:** the "top stations" are the ones with the most trips. Before, they were the first ones by ID.
- **Reward weights:** Move Cost, Diversity Bonus and Proactive Bonus now work. Distance Cost is multiplied by its weight once, not twice.
- **What the agent sees:** the recorded weather and a demand forecast. Before, both were constant.
- **Reported numbers:** all results are measured. Before, values that were not measured were filled with placeholders.

### Article mode: added

- **Learning approaches** to choose from: all pairs of stations or candidate stations, configured reward or the gain over a day without moves, PPO or A2C with their settings, weather and forecast on or off. The method from the article is the default one.
- **Experiments:** all finished trainings with their settings, tested on the same days and kept after a restart.
- **Strategies to compare with:** no moves and a simple rule, with and without the forecast, next to random decisions; bikes and moves per day show the effort.
- **Training charts** during the training, with the level reached without any moves.
- `benchmark.py`, which compares the approaches from the command line and repeats the results in `docs/ARTICLE_MODE.md`.
- The downloaded archive has the normalization statistics and settings next to the model, so the agent can be used elsewhere.
- Tests: about 350 of the backend, with the simulator (before: 17), and 55 of the page; `package-lock.json`, instructions for unpacking the data and for using a trained agent.

### Article mode: fixed

- A fresh installation of the frontend works again (TypeScript is pinned to the version that `react-scripts` needs). The pinned `pip` is gone from `requirements.txt`.
- Reward weights can be typed: the fields keep the focus and accept negative and decimal numbers. The map no longer reloads after each change.
- The default training needs about half of the memory. A training process that stops unexpectedly is reported with the reason instead of waiting forever.
- Cancel stops the training, and a cancelled training cannot leave its results in the next one.
- A failed training shows why. A running or finished one is back after the page is reloaded.
- Weather in the snapshot panel comes from the data; before, it was always 15 °C, Clear and 0 km/h.
- Choosing a date takes less than a second instead of over ten.
- Stations have their real names.
- The map does not need scripts from other servers.
- The last numbers of a training are shown, also when it takes less than a second.

### Security

- The model download gives access only to trained models. Before, it returned any file from the disk.
- The API is available only from the same computer and runs without the debugger.

## 1.0.0 - 2025-08-01

First public release.
