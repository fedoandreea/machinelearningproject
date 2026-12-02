import os
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["LOKY_MAX_CPU_COUNT"] = "12"

import warnings
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from data_loading import load_case1
from evaluation import rmse
from m1_decision_tree_from_scratch import DecisionTreeRegressorScratch
from m2_neural_network_from_scratch import NeuralNetworkScratch

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def affinity_features(data):
    n = data["speed_krpm"].to_numpy()
    return np.column_stack([data["pressure_rise_bar"].to_numpy() / n ** 2, data["power_w"].to_numpy() / n ** 3, n])


def gp_predict(train, test):
    X_train, X_test = affinity_features(train), affinity_features(test)
    scaler = StandardScaler().fit(X_train)
    kernel = (ConstantKernel(1.0, (1e-3, 1e5)) * Matern(length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-3, 1e5), nu=2.5)
              + ConstantKernel(0.1, (1e-4, 1e3)) * RBF(length_scale=[3.0, 3.0, 3.0], length_scale_bounds=(1e-2, 1e5))
              + WhiteKernel(1e-3, (1e-8, 1e1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0)
    gp.fit(scaler.transform(X_train), train["flow_m3_h"].to_numpy() / train["speed_krpm"].to_numpy())
    return gp.predict(scaler.transform(X_test)) * test["speed_krpm"].to_numpy()


def nn_ensemble_predict(train, test, n_models=5):
    X_train, X_test = affinity_features(train), affinity_features(test)
    scaler = StandardScaler().fit(X_train)
    y = train["flow_m3_h"].to_numpy() / train["speed_krpm"].to_numpy()
    y_mean, y_std = y.mean(), y.std()
    predictions = []
    for seed in range(n_models):
        net = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", alpha=1e-4, learning_rate_init=1e-3,
                           batch_size=64, max_iter=1500, tol=0.0, n_iter_no_change=1500, random_state=seed)
        net.fit(scaler.transform(X_train), (y - y_mean) / y_std)
        predictions.append(net.predict(scaler.transform(X_test)) * y_std + y_mean)
    return np.mean(predictions, axis=0) * test["speed_krpm"].to_numpy()


train_data, test_data = load_case1()
raw_columns = ["speed_krpm", "power_w", "pressure_rise_bar"]
X_train, X_test = train_data[raw_columns].to_numpy(), test_data[raw_columns].to_numpy()
y_train, y_test = train_data["flow_m3_h"].to_numpy(), test_data["flow_m3_h"].to_numpy()

tree = DecisionTreeRegressorScratch(max_depth=20, min_samples_leaf=1).fit(X_train, y_train)
network = NeuralNetworkScratch(hidden_layers=(64, 64), activation="relu", alpha=1e-4, learning_rate=1e-3).fit(X_train, y_train)
blend = 0.5 * gp_predict(train_data, test_data) + 0.5 * nn_ensemble_predict(train_data, test_data)

models = [("M1 decision tree", tree.predict(X_test)),
          ("M2 neural network", network.predict(X_test)),
          ("M3 GP and network ensemble", blend)]

os.makedirs("figures", exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (name, prediction) in zip(axes, models):
    ax.scatter(y_test, y_test - prediction, s=12, alpha=0.7)
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title(f"{name} (test RMSE {rmse(y_test, prediction):.2f})")
    ax.set_xlabel("Actual flow Q [m³/h]")
axes[0].set_ylabel("Error (actual − predicted) [m³/h]")
fig.tight_layout()
fig.savefig("figures/case1_error_vs_flow.png", dpi=200)

n = train_data["speed_krpm"].to_numpy()
dp = train_data["pressure_rise_bar"].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
left = axes[0].scatter(dp, y_train, c=n, cmap="viridis", s=10)
axes[0].set_xlabel("Pressure rise Δp [bar]")
axes[0].set_ylabel("Flow Q [m³/h]")
axes[0].set_title("Raw variables")
axes[1].scatter(dp / n ** 2, y_train / n, c=n, cmap="viridis", s=10)
axes[1].set_xlabel("Head coefficient Δp/n² [bar/krpm²]")
axes[1].set_ylabel("Flow coefficient Q/n [m³/h/krpm]")
axes[1].set_title("Affinity coordinates")
fig.colorbar(left, ax=axes, label="Speed n [krpm]")
fig.savefig("figures/case1_affinity_collapse.png", dpi=200, bbox_inches="tight")

plt.show()