from sklearn.ensemble import RandomForestClassifier
from configs.config import random_state

def get_random_forest_model():
    model = RandomForestClassifier(
        random_state= random_state
    )
    return model