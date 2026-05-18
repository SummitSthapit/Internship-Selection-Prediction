import joblib
import torch

def save_object(object_to_save, filename):
    joblib.dump(object_to_save, f"saved_models/{filename}.pkl")

def load_model(filename):
    return joblib.load(f"saved_models/{filename}.pkl")

def save_pytorch_model(model, filename):
    torch.save(model.state_dict(), f"saved_models/{filename}.pth")