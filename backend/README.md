# iREbikeLANCE – Backend

The **iREbikeLANCE** backend simulates a bike-sharing system on historical data, trains reinforcement learning agents that rebalance it, tests them against other strategies and serves the web interface.

## 🛠 Technologies

- Python 3.10 - 3.13
- Flask – REST API
- Stable Baselines3 and PyTorch – reinforcement learning (PPO, A2C)
- Gymnasium – interface of the simulation environment
- NumPy, Pandas, Numba – data handling and simulation
- pytest – tests

## 🚀 Getting Started

Create a virtual environment, install the dependencies and unpack the data as described in the [main README](../README.md#-getting-started). Then run:

```bash
python app.py
```

The API will be available at http://127.0.0.1:5000. Its endpoints are described in the [API documentation](../API_DOCUMENTATION.md).

## 🧪 Testing

```bash
pip install -r test_requirements.txt
python -m pytest
```

The tests use a small dataset that they create themselves, so the data does not have to be unpacked.

## 📁 Project Structure

```
backend/
├── app.py               # Entry point (Flask server), training process and its status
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
