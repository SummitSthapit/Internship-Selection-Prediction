import matplotlib.pyplot as plt
import seaborn as sns

# confusion matrix
def plot_confusion_matrix(conf_matrix, title):
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(f'outputs/{title}_confusion_matrix.png')
    plt.close()

# training loss curve
def plot_training_loss(losses):
    plt.figure(figsize=(8, 6))
    plt.plot(losses, marker='o')
    plt.title("Training Loss Curve")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(f'outputs/Training_Loss_Curve.png')
    plt.close()

# feature importance
def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_

    plt.figure(figsize=(12, 8))
    plt.barh(feature_names, importances)
    plt.title(f"Feature Importance from {model}")
    plt.xlabel('Importance')
    plt.savefig(f'outputs/{model}_feature_importance.png')
    plt.close()

#model comparision
def plot_model_comparsion(results):
    model_names = list(results.keys())
    accuracies = [results[model]['accuracy'] for model in model_names]
    plt.figure(figsize=(8, 6))
    plt.bar(model_names, accuracies)
    plt.title("Model Comparision")
    plt.xlabel('Model')
    plt.ylabel('Accuracy')
    plt.savefig(f'outputs/Model_Comparision.png')
    plt.close()
    


