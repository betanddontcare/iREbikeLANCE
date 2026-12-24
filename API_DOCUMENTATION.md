# iREbikeLANCE API Documentation

The backend listens on `http://localhost:5000`. Requests and answers are in JSON. A refused request has the status 4xx, a short reason in `error` and usually an explanation in `message`.

## Simulator

All addresses start with `/api/simulator`. Requests and answers are JSON. A mistake gives the status 400 and `{"error": "what is wrong"}`; a simulation that is
no longer in the memory gives 404.

| Address | Method | What it does |
| --- | --- | --- |
| `/info` | GET | the system: stations, days with data, whether the weather and the work of the operator are known, the default scenario and training |
| `/strategies` | GET | everything that can move bikes: built-in strategies, own ones and trained agents with their results |
| `/runs` | POST | start simulations, see below; answers with `{"id": ...}` |
| `/runs` | GET | the last simulations with their state and main result |
| `/runs/<id>` | GET | state (`waiting`, `running`, `done`, `cancelled`, `error`), progress and all results |
| `/runs/<id>` | DELETE | stop a working simulation or forget a finished one |
| `/runs/<id>/replay?scenario=0&day=0` | GET | one day of the first simulation: bikes at stations every 10 minutes, all trips, lost requests, stops of trucks |
| `/runs/<id>/report` | GET | archive with a page, tables and scenarios |
| `/agents` | POST | train a new agent: `{"name": "My agent", "training": {...}}`; one at a time |
| `/agents/<id>/stop` | POST | stop a training; what the agent has learned so far can be used |
| `/agents/<id>` | DELETE | delete an agent |

Simulations work in the background, one run after another, and the last 12 runs stay in the memory of the backend.

```python
import time

import requests

API = 'http://localhost:5000/api/simulator'
scenarios = [                                       # settings: docs/SCENARIOS.md
    {'name': 'Nobody', 'strategy': 'none', 'days': 7},
    {'name': 'Three trucks', 'strategy': 'planner', 'days': 7, 'fleet': {'trucks': 3}}
]
run = requests.post(f'{API}/runs', json={'scenarios': scenarios, 'repeats': 5}).json()['id']
while (state := requests.get(f'{API}/runs/{run}').json())['status'] in ('waiting', 'running'):
    time.sleep(1)
for answer in state['answers']:
    mean, margin = answer['table']['served_share']
    print(f"{answer['scenario']['name']}: {mean:.1%} ± {margin:.1%}")
```

One setting with several values: `{"scenario": {...}, "setting": "fleet.trucks", "values": [0, 2, 5], "repeats": 5}`.

---

## Article mode

### System Status
- `GET /health` - Check that the backend is running
- `GET /api/system/status` - Get system health and status
- `GET /api/data_info` - Get data loading status, the optimal configuration and the ready-made learning approaches

### Data Endpoints  
- `GET /api/available_timestamps` - List available data snapshots
- `GET /api/stations?timestamp={timestamp}` - Get station states
- `GET /api/weather?timestamp={timestamp}` - Get weather for the closest hour (without `timestamp`: for all hours)

### Training Endpoints
- `POST /api/train` - Start training with custom configuration (see below)
- `GET /api/training/status` - Get current training progress; `status` is `idle`, `training`, `completed`, `failed` (reason in `error`) or `cancelled`; `training_metrics` grows during the training
- `POST /api/training/cancel` - Cancel ongoing training
- `GET /api/training/reward_weights` - Get optimal reward weights
- `GET /api/config/optimal` - Get optimal configuration

### Model Management
- `GET /api/training/runs` - List finished trainings with their settings, results and tests, the newest first
- `POST /api/training/compare_models` - Test a trained agent and the strategies that do not learn on every day of `testPeriod` (`{"start": "2023-11-16", "end": "2023-11-22"}`). `run` is the `id` from the list of trainings (default: the last one since the backend was started). The results are saved with the training
- `GET /api/model/download?run={id}` - Download the trained agent with its normalization statistics, settings and results
- `GET /api/model/download?path={path}` - Download only the file of the model (only from `backend/data/trained_models`)

### Starting a Training

```json
{
  "numStations": 100,
  "steps": 500000,
  "seed": 42,
  "device": "auto",
  "maxBikes": "all",
  "trainingDateRange": {"start": "2023-05-15", "end": "2023-11-15"},
  "rewardWeights": {
    "stepPenalty": -0.003, "distErrorCoef": -0.12, "moveCostCoef": -0.003,
    "emptyStationPenalty": -0.25, "fullStationPenalty": -0.25, "tripFailurePenalty": -1.5,
    "diversityBonus": 0.03, "successfulTripBonus": 0.02, "proactiveBonus": 0.01,
    "distanceCostFactor": -0.002
  },
  "approach": {
    "action_space": "candidates", "n_candidates": 10, "reward_mode": "gain",
    "algorithm": "PPO", "learning_rate": 0.0003, "gamma": 0.9,
    "n_envs": 8, "rollout_steps": 8192, "batch_size": 512,
    "use_weather": true, "use_forecast": true
  }
}
```

`numStations`, `steps`, `trainingDateRange` and all `rewardWeights` are required. `approach` needs only the settings that differ from the default ones, which follow the SoftwareX article:

| Setting | Default | Values |
| --- | --- | --- |
| `action_space` | `"all"` | `"all"` pairs of stations or `"candidates"` |
| `n_candidates` | 10 | 2-50, used with `"candidates"` |
| `reward_mode` | `"configured"` | `"configured"` or `"gain"` over the same day without moves |
| `algorithm` | `"PPO"` | `"PPO"` or `"A2C"` |
| `learning_rate` | 0.0003 | up to 1 |
| `gamma` | 0.99 | 0-1 |
| `n_envs` | 1 | 1-64 simulations side by side |
| `rollout_steps` | 2048 | steps per update, in all simulations together; at least twice `n_envs`. For A2C about 5 times `n_envs` works well |
| `batch_size` | 64 | from 2, used by PPO |
| `use_weather`, `use_forecast` | `true` | `true` or `false` |
