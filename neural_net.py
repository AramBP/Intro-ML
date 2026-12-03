import torch
import numpy as np
import pandas as pd
import json
import random
from datetime import datetime

from itertools import product
from preprocess import preprocess
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

torch.manual_seed(0)


def get_data(train_ds, valid_ds, batch_size, shuffle=True):
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle),
        DataLoader(valid_ds, batch_size=batch_size * 2),
    )


def get_model(
    in_features,
    out_features,
    learning_rate,
    n_hidden_layers,
    weight_decay,
    neurons_hidden=None,
    dropout_rate=None,
):
    if neurons_hidden is None:
        neurons_hidden = int((in_features + out_features) / 2)

    if dropout_rate is None:
        dropout_rate = 0.2

    layers = [
        nn.Linear(in_features, neurons_hidden),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
    ]

    for _ in range(n_hidden_layers):
        layers.extend(
            [
                nn.Linear(neurons_hidden, neurons_hidden),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
        )

    layers.append(nn.Linear(neurons_hidden, out_features))

    model = nn.Sequential(*layers)

    # opt = optim.SGD(model.parameters(), lr=learning_rate,weight_decay=weight_decay)
    opt = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    return (model, opt)


def loss_batch(model, loss_func, xb, yb, opt=None):
    loss = loss_func(model(xb), yb)
    if opt is not None:
        loss.backward()
        opt.step()
        opt.zero_grad()
    return loss.item(), len(xb)


def fit(epochs, model, loss_func, opt, train_dl, valid_dl, patience=10):
    train_losses = []
    valid_losses = []

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0

    nepochs = epochs
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            loss, _ = loss_batch(model, loss_func, xb, yb, opt)
            train_losses.append(loss)

        model.eval()
        with torch.no_grad():
            losses, nums = zip(
                *[loss_batch(model, loss_func, xb, yb) for xb, yb in valid_dl]
            )
        val_loss = np.sum(np.multiply(losses, nums)) / np.sum(nums)
        valid_losses.append(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            nepochs = epoch + 1
            break

    # Restore best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)

    return (valid_losses, train_losses, nepochs)


def prepare_folds(k, data_train, seed=0):
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []

    for train_idx, valid_idx in kf.split(data_train):
        train_fold = data_train.iloc[train_idx]
        valid_fold = data_train.iloc[valid_idx]

        X_train, scaling_stats = preprocess(train_fold.drop(columns=["Response"]))
        X_valid, _ = preprocess(valid_fold.drop(columns=["Response"]), scaling_stats)
        X_valid = X_valid.reindex(columns=X_train.columns, fill_value=0)

        X_train = torch.from_numpy(X_train.to_numpy(dtype="float32"))
        X_valid = torch.from_numpy(X_valid.to_numpy(dtype="float32"))
        y_train = torch.from_numpy(train_fold[["Response"]].to_numpy(dtype="float32"))
        y_valid = torch.from_numpy(valid_fold[["Response"]].to_numpy(dtype="float32"))

        y_mean, y_std = y_train.mean(), y_train.std()
        y_train = (y_train - y_mean) / y_std
        y_valid = (y_valid - y_mean) / y_std

        folds.append(
            (
                TensorDataset(X_train, y_train),
                TensorDataset(X_valid, y_valid),
                X_train.size(1),
                y_train.size(1),
            )
        )
    return folds


def kcrossfold(k, param_grid, data_train, loss_func, batch_size, epochs, n_iter=60, seed=123):
    folds = prepare_folds(k, data_train)  # done ONCE
    best_loss, best_params = float("inf"), None

    # Sample n_iter distinct configs from the full grid
    all_configs = list(product(
        param_grid["learning_rate"],
        param_grid["weight_decay"],
        param_grid["hidden_layers"],
        param_grid["neurons_hidden"],
        param_grid["dropout_rate"],
    ))
    rng = random.Random(seed)
    configs = rng.sample(all_configs, min(n_iter, len(all_configs)))

    epoch_hist = []
    for lr, wd, layers, neurons, dropout in configs:       
        fold_losses = []
        for train_ds, valid_ds, in_features, out_features in folds:
            train_dl, valid_dl = get_data(train_ds, valid_ds, batch_size)
            model, opt = get_model(
                in_features, out_features, lr, layers, wd, neurons, dropout
            )
            valid_losses, _, nepochs = fit(
                epochs, model, loss_func, opt, train_dl, valid_dl, patience=10
            )
            epoch_hist.append(nepochs)
            fold_losses.append(min(valid_losses))

        mean_loss = np.mean(fold_losses)
        print(
            f"lr={lr}, wd={wd}, layers={layers}, neurons={neurons}, dropout={dropout} -> {mean_loss:.6f} ± {np.std(fold_losses):.6f}"
        )

        if mean_loss < best_loss:
            best_loss = mean_loss
            epoch_mean = sum(epoch_hist)/len(epoch_hist)
            best_params = dict(
                learning_rate=lr,
                weight_decay=wd,
                hidden_layers=layers,
                neurons_hidden=neurons,
                dropout_rate=dropout,
                epoch_mean=epoch_mean
            )

    return best_params, best_loss

# tune parameters using kcrossfold validation and save the hyperparameters
def tune_params(k, data_train, batch_size, epochs, loss_func):
    # Hyperparameter tuning
    param_grid = {
        "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "weight_decay": [0.0, 0.1, 0.01, 0.001],
        "hidden_layers": [1, 2],
        "neurons_hidden": [16, 32, 64, 128],
        "dropout_rate": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    }

    best_params, best_loss = kcrossfold(k, param_grid, data_train, loss_func, batch_size, epochs)
    # Save hyperparameters to json    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    params_filename = f"best_hyperparameters_{timestamp}.json"
    with open(params_filename, "w") as f:
        json.dump({"hyperparameters": best_params, "cv_loss": best_loss}, f, indent=4)

    print(f"Hyperparameters saved to: {params_filename}")

    return best_params, best_loss


def benchmarks(data_train, data_valid):
    X_train_sk, scaling_stats = preprocess(data_train.drop(columns=["Response"]))

    X_valid_sk, _ = preprocess(data_valid.drop(columns=["Response"]), scaling_stats)

    X_valid_sk = X_valid_sk.reindex(columns=X_train_sk.columns, fill_value=0)
    # Benchmark regressions
    # Linear Regression, Ridge and Lasso regression for comparison (no cross validation yet)
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
    }

    for name, model in models.items():
        model.fit(X_train_sk, data_train["Response"])
        pred = model.predict(X_valid_sk)

        print(f"\n=== {name} ===")
        print("MSE:", mean_squared_error(data_valid["Response"], pred))
        print("R² :", r2_score(data_valid["Response"], pred))


# evaluate the final model and save the model 
def eval_final_model(best_params, best_loss, data_valid, data_train, batch_size):
    X_train_final, train_scaling_stats = preprocess(
        data_train.drop(columns=["Response"])
    )
    feature_columns = X_train_final.columns
    X_train_final = torch.tensor(X_train_final.to_numpy(dtype=np.float32))
    y_train_final = torch.tensor(data_train[["Response"]].to_numpy(dtype=np.float32))

    y_mean = y_train_final.mean()
    y_std = y_train_final.std()

    y_train_final = (y_train_final - y_mean) / y_std

    train_ds = TensorDataset(X_train_final, y_train_final)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    neurons_hidden = None
    if "neurons_hidden" in best_params:
        neurons_hidden = best_params["neurons_hidden"]

    dropout_rate = None
    if "dropout_rate" in best_params:
        dropout_rate = best_params["dropout_rate"]

    final_model, final_opt = get_model(
        X_train_final.shape[1],
        out_features=1,
        learning_rate=best_params["learning_rate"],
        n_hidden_layers=best_params["hidden_layers"],
        weight_decay=best_params["weight_decay"],
        neurons_hidden=neurons_hidden,
        dropout_rate=dropout_rate,
    )
    
    epochs = int(best_params["epoch_mean"])

    for epoch in range(epochs):
        final_model.train()
        for xb, yb in train_dl:
            loss_batch(final_model, loss_func, xb, yb, final_opt)

    print("\nFinal model trained.")

    # Save model and hyperparameters
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    checkpoint = {
        "model_state_dict": final_model.state_dict(),
        "hyperparameters": best_params,
        "cv_loss": best_loss,
        "y_mean": y_mean.item(),
        "y_std": y_std.item(),
        "train_scaling_stats": train_scaling_stats,
    }

    model_filename = f"fire_response_model_{timestamp}.pth"
    torch.save(checkpoint, model_filename)

    print(f"\nModel saved to: {model_filename}")
    # Evaluate best model

    X_test, _ = preprocess(data_valid.drop(columns=["Response"]), train_scaling_stats)

    X_test = X_test.reindex(
        columns=preprocess(data_train.drop(columns=["Response"]))[0].columns,
        fill_value=0,
    )

    X_test = torch.tensor(X_test.to_numpy(dtype=np.float32))

    y_test = data_valid["Response"].values

    final_model.eval()

    with torch.no_grad():
        nn_pred = final_model(X_test)

    nn_pred = nn_pred * y_std + y_mean
    nn_pred = nn_pred.numpy().flatten()

    print("\n=== Neural Network ===")
    print("MSE:", mean_squared_error(data_valid["Response"], nn_pred))
    print("R² :", r2_score(data_valid["Response"], nn_pred))
    # Predict the fire_response_test.csv rows
    test_path = "data/fire_response_test.csv"
    data_test = pd.read_csv(test_path)

    X_test, _ = preprocess(
        data_test.drop(columns=["Response"], errors="ignore"),
        train_scaling_stats,
    )
    X_test = X_test.reindex(columns=feature_columns, fill_value=0)
    X_test = torch.tensor(X_test.to_numpy(dtype=np.float32))

    final_model.eval()
    with torch.no_grad():
        pred_scaled = final_model(X_test).squeeze(1)

    predictions = (pred_scaled * y_std + y_mean).cpu().numpy()

    output = data_test.copy()
    output["Response_prediction"] = predictions
    output.to_csv("fire_response_test_predictions.csv", index=False)
    print("Predictions saved to: fire_response_test_predictions.csv")

data = pd.read_csv("data/fire_response_train.csv")
# Split training data 80/20
perm = torch.randperm(data.shape[0])
data = data.iloc[perm].reset_index(drop=True)

split = int(0.8 * data.shape[0])
data_train = data.iloc[:split]
data_valid = data.iloc[split:]

batch_size = 64
epochs = 100

loss_func = nn.MSELoss()

with open("BEST_PARAMS.json", "r") as f:
  hyperparameters = json.load(f)
best_params = hyperparameters["hyperparameters"]
best_loss = hyperparameters['cv_loss']

k = 10
#best_params, best_loss = tune_params(k, data_train, batch_size, epochs, loss_func)
benchmarks(data_train, data_valid)
eval_final_model(best_params, best_loss, data_valid, data_train, batch_size)
