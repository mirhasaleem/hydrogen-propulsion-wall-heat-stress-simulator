"""
Evaluation script for ML surrogate model
"""
import torch
import pandas as pd
from .model import SurrogateNet
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

def evaluate_surrogate(csv_path, model_path):
    df = pd.read_csv(csv_path)
    X_num = df[['T_flame', 'h_cool', 'L']].values
    X_cat = df[['material']].values
    y_true = df[['max_temp', 'max_stress']].values
    import sklearn
    with torch.serialization.safe_globals([
        sklearn.preprocessing._data.StandardScaler,
        sklearn.preprocessing._encoders.OneHotEncoder
    ]):
        checkpoint = torch.load(model_path, weights_only=False)
    model = SurrogateNet(input_dim=X_num.shape[1]+3, output_dim=2)
    model.load_state_dict(checkpoint['model'])
    x_scaler = checkpoint['x_scaler']
    y_scaler = checkpoint['y_scaler']
    enc = checkpoint['encoder']
    X_cat_enc = enc.transform(X_cat)
    X = np.hstack([X_num, X_cat_enc])
    X = x_scaler.transform(X)
    X = torch.tensor(X, dtype=torch.float32)
    y_pred = model(X).detach().numpy()
    y_pred = y_scaler.inverse_transform(y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rel_err = np.mean(np.abs((y_pred - y_true) / y_true))
    print(f"MSE: {mse:.3e}, R2: {r2:.3f}, RelErr: {rel_err:.3f}")
    # Save metrics to CSV
    import os
    metrics_path = os.path.join(os.path.dirname(model_path), "ml_surrogate_eval_metrics.csv")
    pd.DataFrame([
        {"MSE": mse, "R2": r2, "RelativeError": rel_err}
    ]).to_csv(metrics_path, index=False)
    print(f"Evaluation metrics saved to {metrics_path}")
    # Plot
    plt.figure()
    plt.scatter(y_true[:,0], y_pred[:,0], label='Max Temp')
    plt.scatter(y_true[:,1], y_pred[:,1], label='Max Stress')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--')
    plt.xlabel('True')
    plt.ylabel('Predicted')
    plt.legend()
    plt.title('Surrogate Model Prediction vs Simulation')
    plt.savefig(model_path.replace('.pt', '_eval.png'))
    print(f"Evaluation plot saved to {model_path.replace('.pt', '_eval.png')}")

if __name__ == "__main__":
    import os
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    csv_path = os.path.join(results_dir, "ml_surrogate_dataset.csv")
    model_path = os.path.join(results_dir, "ml_surrogate_model.pt")
    evaluate_surrogate(csv_path, model_path)
