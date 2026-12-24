![iREbikeLANCE Logo](https://i.postimg.cc/28gGYMdd/e36fa2bb-b33b-4491-b034-93130804203f-1.png)

**Intelligent Rebalancing: Reinforcement Learning Agent for Optimal Bike-Sharing Distribution Powered by Historical Usage Data**
---

**iREbikeLANCE** simulates a bike-sharing system with all its stations, users and trucks, and answers questions such as: how many people find no bike, how many trucks pay off, what a
new station would change, and whether a learning agent moves bikes better than simple rules. It works on a whole season of real data from Warsaw and accepts data of other cities.

![Two strategies on the same day in Warsaw](./docs/img/replay.gif)

*The same afternoon without trucks (left) and with five trucks (right). Circles are stations, the larger the more bikes they have; blue dots are bikes on the road and red rings are people who find no bike. After six it starts to rain.*

---

## 🚀 What you can do

*   🗺️ **Watch a day in the city** on one or two synchronized maps: every bike on the road, every truck with its load, everybody who leaves without a bike.
*   🔀 **Compare scenarios:** other trucks and working hours, new or closed stations, more bikes, rain, 20% more people, a concert at the stadium. Every result has its margin of error, and all scenarios meet the same people.
*   💰 **See what pays off:** how much each next truck brings and what it costs.
*   🧠 **Train agents** with reinforcement learning (PPO, A2C, DQN) that decide where trucks go, and test them against the planner, a simple rule and the real operator on days they have not seen.
*   ✍️ **Try your own strategy:** one Python file with one function.
*   🌍 **Use another city:** published trips of many systems can be read as they are, and a recorder collects the current state of stations from public feeds.
*   📄 **Download a report** with tables, maps and everything needed to repeat the simulations. The same works from the command line and in Python.

### Why trust it

*   Replaying the whole season gives back all 18 million recorded readings of stations.
*   The demand model also has people whom the records do not show, because they left with nothing. It was tested on months it had not seen.
*   [Validation](./docs/VALIDATION.md) shows where the simulator agrees with the records and where it does not.

---

## 📊 Results

Five trucks, four weeks from 12 June 2023 that neither the model of demand nor the agents have seen:

| Who moves bikes | People who get a bike [%] | Bikes moved a day | Cost of one more trip [PLN] |
| --- | --- | --- | --- |
| Nobody | 61.2 ± 0.5 | 0 | |
| Simple rule: from the fullest station to the emptiest | 76.0 ± 0.1 | 780 | 2.40 |
| Agent that has learned everything from the beginning | 82.6 ± 0.1 | 1,741 | 1.53 |
| Planner | 84.4 ± 0.1 | 1,555 | 1.42 |
| Agent that chooses among the best tours of the planner | 84.4 ± 0.1 | 1,552 | 1.42 |
| *The real operator, with more and slower vans (estimate)* | *71.1* | *971* | |

*   Reinforcement learning finds a good way of working on its own, much better than the simple rule. It has not beaten a planner that knows the usual demand.
*   The trucks are assumptions: 20 bikes, two minutes for a stop, 70 PLN an hour. With eight small vans at the pace of the real operator the planner reaches 83.7%.
*   Every next truck helps less: from 5 trucks to 8 the share grows from 84.4 to 87.4%, from 8 to 12 to 89.4%.

[All results](./docs/BENCHMARK.md), also for other fleets and for September. To repeat them: `python -m simulator.benchmark` in the `backend` directory (about ten minutes).

---

## 🛠 Getting started

### With Docker

```bash
git clone https://github.com/betanddontcare/iREbikeLANCE.git
cd iREbikeLANCE
docker compose up
```

and open http://localhost:5000.

### Without Docker

You need Python 3.10 - 3.13, Node.js with npm and about 4 GB of free memory.

1.  Backend:
    ```bash
    cd backend
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python app.py
    ```
2.  Page, in another terminal:
    ```bash
    cd frontend
    npm install
    npm start
    ```

The page opens at http://localhost:3000. After `npm run build` the backend serves it itself at http://localhost:5000. The application is available only from the same computer.

The first simulation takes up to half a minute longer, because the engine is being compiled.

### From the command line

```bash
cd backend
python -m simulator example > scenario.json
python -m simulator run scenario.json --report results.zip
python -m simulator sweep scenario.json fleet.trucks 0 1 2 3 5 8
```

---

## 📖 Documentation

| | |
| --- | --- |
| [SIMULATOR.md](./docs/SIMULATOR.md) | how the simulator works |
| [SCENARIOS.md](./docs/SCENARIOS.md) | all settings, results and the command line |
| [STRATEGIES.md](./docs/STRATEGIES.md) | the planner, training of agents, your own strategy |
| [BENCHMARK.md](./docs/BENCHMARK.md) | all strategies compared |
| [VALIDATION.md](./docs/VALIDATION.md) | agreement with the records |
| [DATA.md](./docs/DATA.md) | data of Warsaw and of other cities |
| [ARTICLE_MODE.md](./docs/ARTICLE_MODE.md) | the learning environment from the SoftwareX article |
| [API_DOCUMENTATION.md](./API_DOCUMENTATION.md) | the web interface of the backend |
| [CHANGELOG.md](./CHANGELOG.md) | what has changed since version 1.0.0 |

---

## 🧪 Article mode

The learning environment described in the [SoftwareX article](https://doi.org/10.1016/j.softx.2025.102387) is still here, on its own page: snapshots of stations, a configurable reward, PPO or A2C
agents and their comparison. It needs the raw data, unpacked once with `python unpack_data.py`. [How to use it](./docs/ARTICLE_MODE.md).

---

## 🔧 Technology

*   **Backend:** Python, Flask, Numba (the engine), NumPy, Pandas, Stable-Baselines3 and PyTorch (agents)
*   **Page:** React, Tailwind CSS, Leaflet with streets from OpenStreetMap

### Tests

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
