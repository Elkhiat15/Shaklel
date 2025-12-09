
import torch
from testing.test import predict_test_set
from inference.infer import load_model
from constants.values import *


import pandas as pd
import os

model_path = 'best_models/bilstm-onehot_best.pth'
model = load_model(model_path)
print(f"✓ Model loaded from {model_path}")
print("\n[PHASE 2/3] Generating Test Set Predictions...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
predict_test_set(model)

ce_df = pd.read_csv('data/test_no_diacritics_ce.csv')
submission_df = pd.read_csv('output/submission.csv')
merged_df = ce_df.merge(submission_df, left_on='id', right_on='ID', how='left')[['ID', 'label']]

os.makedirs('output_ce', exist_ok=True)
merged_df.to_csv('output_ce/submission.csv', index=False)