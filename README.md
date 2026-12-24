![iREbikeLANCE Logo](https://i.postimg.cc/28gGYMdd/e36fa2bb-b33b-4491-b034-93130804203f-1.png)

**Intelligent Rebalancing: Reinforcement Learning Agent for Optimal Bike-Sharing Distribution Powered by Historical Usage Data**
---

**iREbikeLANCE** is a comprehensive platform demonstrating the power of Deep Reinforcement Learning (DRL) for optimizing dynamic bike rebalancing in urban Bike-Sharing Systems (BSS). This project provides an interactive frontend to configure, train, and evaluate a Proximal Policy Optimization (PPO) agent within a custom simulation environment built on real-world historical data from Warsaw's BSS.

The core challenge addressed is the inherent demand imbalance in BSS, where stations frequently become empty or full, leading to poor service reliability and user dissatisfaction. iREbikeLANCE tackles this by training an RL agent to learn intelligent, proactive rebalancing strategies.

---

## 🚀 Key Features

*   **Interactive Frontend (React):**
    *   🗺️ **Dynamic Map Visualization:** Display of bike stations with real-time (snapshot-based) bike counts and capacities using Leaflet.
    *   📅 **Historical Data Exploration:** Select and view BSS snapshots for specific dates and times.
    *   🌦️ **Weather Integration:** View weather conditions corresponding to selected snapshots.
    *   ⚙️ **Customizable Reward Function:** Interactively define and tune weights for various components of the RL agent's reward signal (e.g., penalties for empty/full stations, trip failures, movement costs; bonuses for successful trips, diversity, proactive moves).
    *   🧠 **RL Agent Training Control:** Configure training parameters (number of stations, training steps, learning rate, device, etc.) and initiate the training process.
    *   🧭 **Selectable Learning Approaches:** Choose what the agent decides about, how it is rewarded, which algorithm trains it (PPO or A2C) and what it sees, or start from a ready-made set.
    *   📊 **Live Training Monitoring:** Track training progress, view real-time logs, and observe key performance metrics (reward, success rate, distribution error).
    *   📈 **Comprehensive Results & Charts:** Analyze detailed training outcomes, including performance metrics and visualizations of learning curves.
    *   ⚖️ **Model Comparison:** Evaluate your trained agent against strategies that do not learn (no moves, random decisions, a simple rule) under identical test conditions.
    *   🧪 **Experiments:** Every training is kept with its settings, so different approaches and reward weights can be compared on the same test days, also after a restart.
    *   💾 **Model Download:** Download the trained agent with its normalization statistics, settings and results for further use or analysis.
*   **Sophisticated Backend (Flask, Python):**
    *   🔩 **PPO-Based RL Agent:** Utilizes Proximal Policy Optimization for stable and efficient learning of rebalancing policies.
    *   🏙️ **Realistic Simulation Environment:** Custom Gym-compliant environment powered by historical BSS data from Warsaw (over 300 stations, extensive trip/weather/attribute data).
    *   📝 **Rich State Representation:** The RL agent observes a detailed state including bike distribution, station capacities, temporal dynamics, weather conditions, station attributes, demand forecasts (the usual change in the number of bikes at each station over the next two hours, calculated from the training period), and adaptive fill targets.
    *   🌍 **Geospatial Awareness:** Incorporates real-world distances between stations (Haversine formula) to model logistical costs accurately.
    *   🌡️ **Advanced Weather Modeling:** Integrates detailed weather data, impacting simulated user behavior and agent's reward.
    *   🎯 **Adaptive Fill Targets:** Station fill targets are dynamically adjusted based on time of day, day type, historical patterns, and surrounding Points of Interest (POI).
    *   🔧 **Modular Data Processing:** Robust pipelines for loading, cleaning, and transforming diverse datasets.

---

## 💡 Core Innovations & Contributions

This project builds upon and extends concepts from recent research in BSS rebalancing:

1.  **End-to-End RL for Operator-Led Rebalancing:** Directly learns a policy for *where* to move bikes from, *where* to move them to, and *how many* to move, for a large-scale, station-based BSS.
2.  **Highly Granular & Customizable Reward Function:** Enables fine-tuning of the agent's behavior to align with diverse operational goals (service level vs. cost efficiency).
3.  **Integration of Heterogeneous Data:** The agent leverages a rich, multi-dimensional state representation, crucial for learning complex, context-aware strategies.
4.  **Real-World Data & Scalability:** Trained and tested on a comprehensive dataset from a large, operational BSS (Warsaw), demonstrating scalability.
5.  **Proactive & Adaptive Strategies:** The agent learns to anticipate demand and adapt to changing conditions (time, weather, POI context) rather than relying on purely reactive measures.
6.  **Station Overflow Analysis:** Investigates the impact of allowing stations to exceed nominal capacity, revealing practical trade-offs for BSS operators.

---

## 📊 Results

### Current version

Test on 16-22 November 2023, days that were not used in the training (15 May - 15 November 2023), for the 100 busiest stations and the default reward weights. The results of the agents are averages of four trainings with different random seeds (± standard deviation).

| Strategy | Successful trips [%] | Reward per day | Bikes moved per day | Moves per day | Distance per move [km] |
| --- | --- | --- | --- | --- | --- |
| No Moves | 65.2 | -44.4 | 0 | 0 | 0.0 |
| Baseline (Random) | 61.7 ± 0.5 | -52.1 ± 0.7 | 157 ± 5 | 54 ± 1 | 5.2 ± 0.1 |
| Simple Rule | 72.6 | -29.1 | 105 | 49 | 4.3 |
| Simple Rule + Forecast | 74.0 | -26.9 | 129 | 61 | 4.4 |
| Agent: Article, 100,000 steps | 64.3 ± 0.2 | -46.3 ± 0.5 | 26 ± 5 | 12 ± 1 | 4.8 ± 1.0 |
| Agent: Candidate stations, 500,000 steps | 72.5 ± 0.3 | -29.6 ± 0.8 | 86 ± 4 | 46 ± 3 | 4.3 |

*   The agent that chooses among candidate stations reaches the level of the simple rule and moves fewer bikes. It does not beat the rule that also uses the demand forecast.
*   The agent that chooses among all pairs of stations does better than random decisions, but not better than leaving the bikes alone. This is the starting point for your own experiments.

To repeat the test (about half an hour on two processor cores):

```bash
cd backend
python benchmark.py --seeds 42 1 2 3
```

The agents may differ by about one percentage point on another computer, even with the same seeds, because the number of processor threads changes the rounding of the calculations.

### Published earlier

These results come from the [research paper](https://www.researchgate.net/publication/391807731_Intelligent_Rebalancing_Reinforcement_Learning_Agent_for_Optimal_Bike-Sharing_Distribution_Powered_by_Historical_Usage_Data) behind this project. Later versions of the software corrected the simulation, the training and the test (see the [changelog](./CHANGELOG.md)), so their results are different and should not be compared with these.

*   **Significant Success Rate Improvement:** The trained PPO agent achieved a trip success rate of **80.60%** on unseen test data, a dramatic improvement from a baseline model's 5.56%.
*   **Efficient Relocations:** Reduced average bike relocation distances by **41%** compared to early-stage models, optimizing logistical costs.
*   **Effective Distribution Management:** Systematically reduced mean distribution error and the occurrence of empty or critically full stations.
*   **Impact of Flexible Capacity:** Allowing a modest 5% station overflow (bikes locked to other bikes) increased the trip success rate by an additional **10.7 percentage points** with minimal impact on operational costs.

---

## 🏙️ New Simulator

`backend/simulator` is a new engine that will take over the simulation in version 2.0. It works in continuous time, for periods from an hour to a whole season, and was checked against 18 million recorded station readings: replaying the season gives every one of them back. It separates the operator's relocations from the trips of users and estimates the demand hidden by empty stations. It does not need the raw data, only `backend/data/warsaw_2023.npz` from this repository.

*   [How it works and how to use it](./docs/SIMULATOR.md)
*   [Validation against the records](./docs/VALIDATION.md)

---

## 🛠 Technology Stack

*   **Frontend:** React, JavaScript, Tailwind CSS, Leaflet.js, Lucide React (icons)
*   **Backend:** Python, Flask, Stable Baselines3 (PPO, A2C), Pandas, NumPy
*   **Simulation:** Custom OpenAI Gym/Gymnasium-compliant environment
*   **Data:** JSON, CSV

---

## 🚀 Getting Started

### Prerequisites

*   Node.js and npm (for frontend)
*   Python 3.10 - 3.13 and pip (for backend)
*   About 4 GB of free memory for training with the default settings
*   Git

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/betanddontcare/iREbikeLANCE.git
    cd iREbikeLANCE
    ```

2.  **Backend Setup:**
    ```bash
    cd backend
    python -m venv venv
    # Activate virtual environment
    # Windows:
    # venv\Scripts\activate
    # macOS/Linux:
    # source venv/bin/activate
    pip install -r requirements.txt
    ```

    Unpack the data, still in the `backend` directory (about 1.3 GB, it can take a few minutes):
    ```bash
    python -c "import glob, os, zipfile; [zipfile.ZipFile(z).extractall(os.path.dirname(z)) for z in glob.glob('data/*.zip') + glob.glob('data/snapshots_json_data/*.zip')]"
    ```

3.  **Frontend Setup:**
    ```bash
    cd ../frontend # Assuming you are in the backend directory
    npm install
    ```

### Running the Application

1.  **Start the Backend Server:**
    Navigate to the `backend` directory and run:
    ```bash
    # Ensure your virtual environment is activated
    python app.py
    ```
    The backend API will be available at `http://localhost:5000`, only from this computer (to change it, see `API_CONFIG` in `config.py`).

2.  **Start the Frontend Development Server:**
    Navigate to the `frontend` directory and run:
    ```bash
    npm start
    ```
    The frontend will typically open automatically in your browser at `http://localhost:3000`.

---

## 📖 Usage Guide

1.  **Explore Data:** Use the map and date/time pickers on the main screen to visualize historical station states and weather conditions.
2.  **Configure Reward Weights:** Navigate to the "Reward Function Configuration" section in the sidebar. Adjust the weights for each component to guide the agent's learning. Reset to research-backed optimal weights if needed.
3.  **Choose a Learning Approach:** In the "Learning Approach" section, select a ready-made set or combine the settings yourself (see [Learning approaches](#-learning-approaches)).
4.  **Set Training Parameters:** In the "Training Configuration" section, define parameters like the number of stations, training steps, bikes/users limit, device, and training/testing date ranges.
5.  **Start Training:** Click the "Start Training with Custom Rewards" button. Each training episode is one day drawn at random from the training period (both dates included).
6.  **Monitor Progress:** Observe the training progress bar, live console logs, and real-time metrics (timestep, episodes, average reward, loss, elapsed time). The training charts grow after every evaluation and show the level reached on the same days without any moves, which a useful agent has to beat.
7.  **Analyze Results:** Once training is complete, the "Training Results" section displays the success rate, average reward and bikes moved on 10 days of the training period, and the training time.
8.  **Compare Models:** Click "Compare vs Baseline" to test your trained model and the strategies that do not learn on every day of the testing period, with the stations and reward weights used in the training.
9.  **Compare Experiments:** The "Experiments" section lists all finished trainings with their settings. Test them together on the selected testing period to see which approach or which reward weights work best. The trainings are kept in `backend/data/trained_models`; delete a folder there to remove its training from the list.
10. **Download Model:** Download a `*.zip` archive with the trained agent and everything needed to use it (see [Using a trained agent](#using-a-trained-agent)).
11. **API Documentation:** [API Documentation](./API_DOCUMENTATION.md)

---

## 🧭 Learning Approaches

| Setting | Values | Meaning |
| --- | --- | --- |
| Stations to choose from | all pairs, candidates | At each step the agent chooses any source, any destination and 0-19 bikes, or one of the largest surpluses, one of the largest shortages and what part of the possible transfer to carry out. |
| Reward in training | as configured, gain | The reward from the weights, or how much higher it is than on the same day without moves. The best moves are the same in both cases, but the gain does not depend on how busy the day is, so their effect is easier to learn. |
| Algorithm | PPO, A2C | Both from Stable Baselines3, with their learning rate, discount factor, number of simulations running side by side, steps per update and batch size (PPO). |
| What the agent sees | weather, demand forecast | Recorded weather of the current hour and the usual change in the number of bikes at each station over the next two hours, calculated from the training period. |

Ready-made sets, defined in `APPROACH_PRESETS` in `backend/config.py`:

*   **Article** (default): the method described in the SoftwareX article. All pairs of stations, configured reward, PPO, discount factor 0.99, 100,000 steps.
*   **Candidate stations:** 10 sources and 10 destinations, gain reward, PPO, discount factor 0.9, 8 simulations, 500,000 steps. It takes about as long as the default one.

### Comparing approaches from the command line

`benchmark.py` trains the ready-made sets with several random seeds and prints a table like the one in [Results](#-results). Its trainings are also visible in the "Experiments" section. See `python benchmark.py --help` for the stations, periods and steps.

### Using a trained agent

Unpack the downloaded archive in `backend/data/trained_models/my_agent` and run in the `backend` directory:

```python
from approaches import make_agent_env
from evaluation import create_test_simulation, load_agent

model, normalizer, setup = load_agent('data/trained_models/my_agent')
simulation = create_test_simulation(setup, '2023-11-16', '2023-11-16')
env = make_agent_env(simulation, setup['approach'])

obs, _ = env.reset()
done = False
while not done:
    action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
    obs, reward, done, _, info = env.step(action)
    if info['bikes_moved'] > 0:
        print(info['bikes_moved'], 'bikes from', info['from_station_id'], 'to', info['to_station_id'])
```

### Adding your own approach

*   Another algorithm for `MultiDiscrete` actions: add it to `ALGORITHMS` and its settings to `create_model` in `backend/approaches.py`.
*   Another choice of actions, observations or rewards: write a Gymnasium wrapper of `BikeSharingEnv` like `CandidateActions` or `GainReward` in the same file.
*   A strategy without learning to compare with: add it to `evaluate_reference_strategies` in `backend/evaluation.py`.

---

## 🧪 Tests

```bash
cd backend
pip install -r test_requirements.txt
python -m pytest

cd ../frontend
npm test
```

---

## 👨‍🔬 Authors & Acknowledgements

This project is based on research conducted by:

*   **Dr. Eng. Igor Betkier** (Project Coordinator & System Architecture)

Affiliated with the Faculty of Civil Engineering and Geodesy, Military University of Technology, Warsaw, Poland.

The UI and simulation environment are inspired by the findings and methodologies presented in their research paper "Intelligent Rebalancing: Reinforcement Learning Agent for Optimal Bike-Sharing Distribution Powered by Historical Usage Data".
[Read the paper on ResearchGate](https://www.researchgate.net/publication/391807731_Intelligent_Rebalancing_Reinforcement_Learning_Agent_for_Optimal_Bike-Sharing_Distribution_Powered_by_Historical_Usage_Data)

### How to cite

> Betkier, I. (2025). iREbikeLANCE: Reinforcement learning agent for optimal bike-sharing distribution powered by historical usage data. *SoftwareX*, 32, 102387. https://doi.org/10.1016/j.softx.2025.102387

The article describes [version 1.0.0](https://github.com/betanddontcare/iREbikeLANCE/releases/tag/v1.0.0). Please give the version you used, because the results depend on it (see the [changelog](./CHANGELOG.md)).
