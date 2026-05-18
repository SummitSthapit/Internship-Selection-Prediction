import torch

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,confusion_matrix, classification_report)

def evualate_pytorch_model(model, X_test_scaled, y_test):
    model.eval()
    X_tensor = torch.FloatTensor(X_test_scaled)
    
    with torch.no_grad():
        outputs = model(X_tensor)

    predictions = (outputs >= 0.5).int().numpy().squeeze()

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)
    
    recall = recall_score(y_test, predictions)
    
    f1 = f1_score(y_test, predictions)

    conf_matrix = confusion_matrix(y_test, predictions)

    class_report = classification_report(y_test, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": conf_matrix,
        "classification_report": class_report
    }