import pandas as pd

df = pd.read_csv('results/mt5google/mt5-base-dan/checkpoint-800-dan.csv')

incorrect = df[df['target'] != df['predicted']]
print(incorrect.head())