# iREbikeLANCE – Backend

The **iREbikeLANCE** backend simulates a bike-sharing system on historical data, trains reinforcement learning agents that rebalance it, tests them against other strategies and serves the web interface.

The simulator is in [`simulator`](../docs/SIMULATOR.md); the other files belong to the [article mode](../docs/ARTICLE_MODE.md).

## 🛠 Technologies

- Python 3.10 - 3.13
- Flask – REST API
- Stable Baselines3 and PyTorch – reinforcement learning (PPO, A2C)
- Gymnasium – interface of the simulation environment
- NumPy, Pandas, Numba – data handling and simulation
- pytest – tests

## 🚀 Getting Started

Create a virtual environment and install the dependencies as described in the [main README](../README.md#-getting-started). Then run:

```bash
python app.py
```

The API will be available at http://127.0.0.1:5000. Its endpoints are described in the [API documentation](../API_DOCUMENTATION.md).

## 🧪 Testing

```bash
pip install -r test_requirements.txt
python -m pytest
```

The tests use the data set of the simulator and small ones that they create themselves, so the raw data do not have to be unpacked.

## 📁 Project Structure

```
backend/
├── app.py               # Entry point (Flask server); article mode: training process and its status
├── simulator/           # The simulator (docs/SIMULATOR.md)
├── own_strategies/      # Your own strategies, one file each (docs/STRATEGIES.md)
├── unpack_data.py       # Unpacks the raw data for the article mode
├── config.py            # Data files, reward weights, ready-made learning approaches
├── data_processing.py   # Loading trips, bike counts, weather and station attributes
├── environment.py       # Simulation of the bike-sharing system (BikeSharingEnv)
├── approaches.py        # Learning approaches: actions, rewards, algorithms
├── training.py          # Training of an agent
├── evaluation.py        # Tests of agents and strategies that do not learn
├── runs.py              # Finished trainings saved on the disk
├── benchmark.py         # Comparison of approaches from the command line
├── utils.py             # Utility functions
├── tests/
└── data/
```

## 👨‍🔬 Authors

Developed by: Dr. Eng. Igor Betkier – Project coordinator & system architecture

## 📬 Contact

For collaboration or technical inquiries, please contact:
📧 igor.betkier@wat.edu.pl
🌍 https://github.com/betanddontcare
