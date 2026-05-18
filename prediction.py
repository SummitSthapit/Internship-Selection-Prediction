import numpy as np
import torch

from src.models.neural_model import get_neural_model
from src.utilss.model_saver import load_model

#Number of features
N_FEATURES = 19

#Loading all saved models and the scaler
scaler         = load_model("scaler")
logistic_model = load_model("logistic_regression_model")
rf_model       = load_model("random_forrest_model")

# PyTorch only saves weights, so rebuilding the architecture first
nn_model = get_neural_model(N_FEATURES)
nn_model.load_state_dict(torch.load("saved_models/neural_network_model.pth",
                                    map_location=torch.device("cpu")))
nn_model.eval()

# ── Collecting input from user
print("\n===== Internship Selection Predictor =====\n")

cgpa                = float(input("CGPA (e.g. 8.5): "))
skills_score        = int(input("Skills Score (0-10): "))
projects_count      = int(input("Projects Count: "))
internships_done    = int(input("Internships Done: "))
communication_score = int(input("Communication Score (0-10): "))
aptitude_score      = int(input("Aptitude Score (0-10): "))
coding_test_score   = int(input("Coding Test Score (0-10): "))
resume_score        = int(input("Resume Score (0-10): "))
extracurricular     = 1 if input("Extracurricular Activities? (yes/no): ").strip().lower() == "yes" else 0
college_tier_input  = input("College Tier (1 / 2 / 3): ").strip()
college_tier        = {"1": 0, "2": 1, "3": 2}.get(college_tier_input, 1) 
hackathons          = int(input("Hackathons Participated: "))
certifications      = int(input("Certifications Count: "))
linkedin_score      = int(input("LinkedIn Activity Score (0-10): "))
github_score        = int(input("GitHub Score (0-10): "))
soft_skills_score   = int(input("Soft Skills Score (0-10): "))
interview_score     = int(input("Interview Score (0-10): "))
consistency_score   = int(input("Consistency Score (0-10): "))
backlogs            = int(input("Backlogs: "))
placement_training  = 1 if input("Placement Training? (yes/no): ").strip().lower() == "yes" else 0

# ── Building the feature array 
student = np.array([[
    cgpa,
    skills_score,
    projects_count,
    internships_done,
    communication_score,
    aptitude_score,
    coding_test_score,
    resume_score,
    extracurricular,
    college_tier,
    hackathons,
    certifications,
    linkedin_score,
    github_score,
    soft_skills_score,
    interview_score,
    consistency_score,
    backlogs,
    placement_training,
]])

# Scaling 
student_scaled = scaler.transform(student)


# Run predictions 

# Logistic Regression
lr_prob     = logistic_model.predict_proba(student_scaled)[0][1]
lr_selected = lr_prob >= 0.5

# Random Forest
rf_prob     = rf_model.predict_proba(student_scaled)[0][1]
rf_selected = rf_prob >= 0.5

# Neural Network
student_tensor = torch.FloatTensor(student_scaled)
with torch.no_grad():
    nn_prob = float(nn_model(student_tensor).squeeze())
nn_selected = nn_prob >= 0.5

# Ensemble — majority vote (at least 2 out of 3 models agree)
votes           = [lr_selected, rf_selected, nn_selected]
ensemble_result = sum(votes) >= 2

# Print results
print("\n========== Prediction Results ==========")
print(f"  Logistic Regression : {'SELECTED ✓' if lr_selected else 'NOT SELECTED ✗'}  (confidence: {lr_prob:.1%})")
print(f"  Random Forest       : {'SELECTED ✓' if rf_selected else 'NOT SELECTED ✗'}  (confidence: {rf_prob:.1%})")
print(f"  Neural Network      : {'SELECTED ✓' if nn_selected else 'NOT SELECTED ✗'}  (confidence: {nn_prob:.1%})")
print("  ----------------------------------------")
print(f"  Final Decision      : {'SELECTED ✓' if ensemble_result else 'NOT SELECTED ✗'}  (majority vote)")
print("=========================================\n")