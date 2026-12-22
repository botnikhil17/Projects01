# Startup Profit Prediction

A Python machine learning exercise that estimates startup profit from R&D spending, administration costs, marketing expenses and location.

## Current implementation

- `model.py`: linear regression training script using the 50 Startups dataset.
- `app.py`: Flask application with a prediction route.
- `model.pkl`: previously committed serialized model artifact.
- `Procfile`: deployment entry point.

The earlier documentation referenced additional models and notebooks, but those files are not included in the current repository. No model-performance claim is made here without reproducible evaluation.

## Dataset

The training script expects `50_Startups.csv` containing R&D Spend, Administration, Marketing Spend, State and Profit. The dataset is not currently included. Use a copy you are authorized to access and distribute.

## Setup

```bash
git clone https://github.com/botnikhil17/Projects01.git
cd Projects01
python -m venv .venv
```

Activate the environment, install the project dependencies and provide the dataset before training. Only load serialized model files you created or trust.

## Project status

This is a learning project, not a production application. Evaluation results and the original training dataset are not available in the public repository.

## Attribution

Earlier project documentation credited **Sri Ram Sai Pavan Relangi** and linked to [Startup_Profit_Prediction](https://github.com/rsrsp21/Startup_Profit_Prediction). That attribution is retained here. Verify the origin and licensing of any reused code or data before redistribution; no claim of ownership of third-party material is implied.
