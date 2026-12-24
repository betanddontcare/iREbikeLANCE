# iREbikeLANCE API Documentation

The backend listens on `http://localhost:5000`. Requests and answers are in JSON. A refused request has the status 4xx, a short reason in `error` and usually an explanation in `message`.

## Backend Endpoints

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

## Starting a Training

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
