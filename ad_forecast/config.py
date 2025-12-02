import os

# Default paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, '..')

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

# Model Hyperparameters (can be expanded)
TEST_SIZE = 0.2
RANDOM_STATE = 42
