"""
Training script for ML surrogate model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from .model import SurrogateNet
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm
import numpy as np

def train_surrogate(csv_path, model_save_path, epochs=300, batch_size=32):
    df = pd.read_csv(csv_path)
    X_num = df[['T_flame', 'h_cool', 'L']].values
    X_cat = df[['material']].values
    y = df[['max_temp', 'max_stress']].values
    # One-hot encode material
    enc = OneHotEncoder(sparse_output=False)
    X_cat_enc = enc.fit_transform(X_cat)
    X = np.hstack([X_num, X_cat_enc])
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X = x_scaler.fit_transform(X)
    y = y_scaler.fit_transform(y)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = SurrogateNet(input_dim=X.shape[1], output_dim=2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for epoch in tqdm(range(epochs)):
        for xb, yb in loader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save({'model': model.state_dict(), 'x_scaler': x_scaler, 'y_scaler': y_scaler, 'encoder': enc}, model_save_path)

if __name__ == "__main__":
    import os
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    csv_path = os.path.join(results_dir, "ml_surrogate_dataset.csv")
    model_save_path = os.path.join(results_dir, "ml_surrogate_model.pt")
    print(f"Training surrogate model on {csv_path} ...")
    train_surrogate(csv_path, model_save_path, epochs=300, batch_size=32)
    print(f"Model saved to {model_save_path}")
