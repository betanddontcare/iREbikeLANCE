# iREbikeLANCE API Documentation

## Backend Endpoints

### System Status
- `GET /api/system/status` - Get system health and status
- `GET /api/data_info` - Get data loading status

### Data Endpoints  
- `GET /api/available_timestamps` - List available data snapshots
- `GET /api/stations?timestamp={timestamp}` - Get station states
- `GET /api/weather?timestamp={timestamp}` - Get weather for the closest hour (without `timestamp`: for all hours)

### Training Endpoints
- `POST /api/train` - Start training with custom configuration
- `GET /api/training/status` - Get current training progress; `status` is `idle`, `training`, `completed`, `failed` (reason in `error`) or `cancelled`
- `POST /api/training/cancel` - Cancel ongoing training
- `GET /api/training/reward_weights` - Get optimal reward weights

### Model Management
- `POST /api/training/compare_models` - Compare trained vs baseline on every day of `testPeriod` (`{"start": "2023-11-16", "end": "2023-11-22"}`)
- `GET /api/model/download?path={path}` - Download trained model (only files from `backend/data/trained_models`)
