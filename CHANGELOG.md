# Changelog

Version 1.0.0 is the one described in the [SoftwareX article](https://doi.org/10.1016/j.softx.2025.102387) and stays available as the [v1.0.0 release](https://github.com/betanddontcare/iREbikeLANCE/releases/tag/v1.0.0).

## Unreleased

**Trainings and tests give different results than in version 1.0.0**, because errors in the simulation, the rewards and the tests were corrected. Compare only results of the same version. Every training saves the version it was made with.

### Corrections that change the results

- **Training days:** every episode is a day drawn at random from the training period. Before, every episode was its first day.
- **Test days:** the comparison covers every day of the Testing Period selected in the form, including its last day. Before, it was always 16 November 2023 only.
- **Tested agent:** it is tested on whole days, like the other strategies, with observations normalized as in the training and with the stations, bikes and rewards from its training.
- **Stations:** the "top stations" are the ones with the most trips. Before, they were the first ones by ID.
- **Reward weights:** Move Cost, Diversity Bonus and Proactive Bonus now work. Distance Cost is multiplied by its weight once, not twice.
- **What the agent sees:** the recorded weather and a demand forecast. Before, both were constant.
- **Reported numbers:** all results are measured. Before, values that were not measured were filled with placeholders.

### Added

- **New simulator** (`backend/simulator`): continuous time, real durations of trips, bikes next to full racks as in Warsaw, months without a reset, trucks with capacity and working hours. The cleaned Warsaw data are in one 12 MB file, so nothing has to be unpacked.
- **Demand model** with the people who found no bike, and random days drawn from it.
- **Validation report** (`docs/VALIDATION.md`), which also explains the anomaly of 10-11 October 2023 and separates the operator's relocations from the trips of users.
- **Learning approaches** to choose from: all pairs of stations or candidate stations, configured reward or the gain over a day without moves, PPO or A2C with their settings, weather and forecast on or off. The method from the article is the default one.
- **Experiments:** all finished trainings with their settings, tested on the same days and kept after a restart.
- **Strategies to compare with:** no moves and a simple rule, with and without the forecast, next to random decisions; bikes and moves per day show the effort.
- **Training charts** during the training, with the level reached without any moves.
- `benchmark.py`, which compares the approaches from the command line and repeats the results in the README.
- The downloaded archive has the normalization statistics and settings next to the model, so the agent can be used elsewhere.
- Tests of the backend (from 17 to 150) and of the frontend, `package-lock.json`, instructions for unpacking the data and for using a trained agent.

### Fixed

- A fresh installation of the frontend works again (TypeScript is pinned to the version that `react-scripts` needs). The pinned `pip` is gone from `requirements.txt`.
- Reward weights can be typed: the fields keep the focus and accept negative and decimal numbers. The map no longer reloads after each change.
- The default training needs about half of the memory. A training process that stops unexpectedly is reported with the reason instead of waiting forever.
- Cancel stops the training, and a cancelled training cannot leave its results in the next one.
- A failed training shows why. A running or finished one is back after the page is reloaded.
- Weather in the snapshot panel comes from the data; before, it was always 15 °C, Clear and 0 km/h.
- Choosing a date takes less than a second instead of over ten.
- Stations have their real names.

### Security

- The model download gives access only to trained models. Before, it returned any file from the disk.
- The API is available only from the same computer and runs without the debugger.

## 1.0.0 - 2025-08-01

First public release.
