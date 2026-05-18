from src.data.data_loader import load_data

from src.preprocessing.preprocessing import preprocess_data

from src.models.logistic_model import get_logistic_model
from src.models.random_forrest_model import get_random_forest_model
from src.models.neural_model import get_neural_model

from src.training.trainer import train_model
from src.training.pytorch_trainer import train_neural_model

from src.evaluation.evualotor import evaluate_model
from src.evaluation.pytorch_evaluator import evualate_pytorch_model

from src.visulaization.plotter import (plot_confusion_matrix,plot_feature_importance,plot_training_loss,plot_model_comparsion,)
from src.visulaization.report_saver import save_classifiaction_report

from configs.config import data_path

from src.utilss.model_saver import (save_pytorch_model,save_object)

def main():

    df = load_data(data_path)
    print("Data loaded successfully. \n")

    (X_trained_scaled,X_test_scaled,y_train,y_test,feature_names,scaler) = preprocess_data(df)
    print("Preprocessing completed. \n")

    save_object(scaler,"scaler")

    logistic_model = get_logistic_model()
    logistic_model = train_model(logistic_model,X_trained_scaled,y_train)
    logistic_results = evaluate_model(logistic_model,X_test_scaled,y_test)
    save_classifiaction_report( logistic_results["classification_report"],
    "logistic_regression_report")
    plot_confusion_matrix(logistic_results["confusion_matrix"],"Logistic Regression Confusion Matrix")
    save_object(logistic_model,"logistic_regression_model")

    rf_model = get_random_forest_model()
    rf_model = train_model(rf_model,X_trained_scaled,y_train)
    rf_results = evaluate_model(rf_model,X_test_scaled,y_test)
    save_classifiaction_report(rf_results["classification_report"],"random_forrest_report")
    plot_confusion_matrix(rf_results["confusion_matrix"],"Random Forrest Confusion Matrix")
    plot_feature_importance(rf_model,feature_names)
    save_object(rf_model,"random_forrest_model")

    nn_model = get_neural_model(X_trained_scaled.shape[1])
    nn_model, losses = train_neural_model(nn_model,X_trained_scaled,y_train)
    plot_training_loss(losses)
    nn_results = evualate_pytorch_model(nn_model,X_test_scaled,y_test)
    plot_confusion_matrix(nn_results["confusion_matrix"],"Neural Network Confusion Matrix")
    save_pytorch_model(nn_model,"neural_network_model") 
    save_classifiaction_report(nn_results["classification_report"],"neural_network_report")

    all_results = {"Logistic Regression":logistic_results,
                   "Random Forrest":rf_results,
                   "Neural Network":nn_results}
    plot_model_comparsion(all_results)
    

    print("FINAL MODEL COMPARISON")
    print(f"Logistic Regression Accuracy: {logistic_results['accuracy']:.4f}")
    print(f"Random Forest Accuracy: {rf_results['accuracy']:.4f}")
    print(f"Neural Network Accuracy: {nn_results['accuracy']:.4f}")
    print("\nProject Pipeline Completed Successfully.\n")

if __name__=="__main__":
    main()


     
    


