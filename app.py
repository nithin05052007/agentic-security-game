from fastapi import FastAPI
import numpy as np

app = FastAPI(title="Agentic Security Game Dispatch API")

# Global state
latest_patrol_plan = np.full((5, 5), 0.04).tolist()
latest_utility = 0.85

@app.get("/api/patrol-strategy")
def get_patrol_strategy():
    return {
        "status": "success",
        "defender_utility": latest_utility,
        "grid_dimensions": [5, 5],
        "patrol_probabilities": latest_patrol_plan
    }