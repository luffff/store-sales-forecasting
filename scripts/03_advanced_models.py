import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import warnings
import os as _os
warnings.filterwarnings("ignore")

ROOT = "C:\\Users\\86183\\Documents\\门店销售额 - 时间序列预测"
TRAIN_PATH = ROOT + "\\train.csv"
STORES_PATH = ROOT + "\\stores.csv"
OIL_PATH = ROOT + "\\oil.csv"
HOLIDAYS_PATH = ROOT + "\\holidays_events.csv"
TRANS_PATH = ROOT + "\\transactions.csv"
TEST_PATH = ROOT + "\\test.csv"
SS_PATH = ROOT + "\\sample_submission.csv"
FIG_DIR = ROOT + "\\figures"
OUT_DIR = ROOT + "\\output"
TEMP = _os.environ.get("TEMP", "C:\\temp")

print("=" * 60)
print("Store Sales Forecasting - XGBoost & Neural Network Comparison")
print("=" * 60)

print("\n[1] Loading data...")
train = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
test = pd.read_csv(TEST_PATH, parse_dates=["date"])
stores = pd.read_csv(STORES_PATH)
oil = pd.read_csv(OIL_PATH, parse_dates=["date"])
holidays = pd.read_csv(HOLIDAYS_PATH, parse_dates=["date"])
trans = pd.read_csv(TRANS_PATH, parse_dates=["date"])
print("  train: " + str(train.shape))
print("  test:  " + str(test.shape))

print("\n[2] Feature engineering...")
for df in [train, test]:
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["dayofyear"] = df["date"].dt.dayofyear
    df["quarter"] = df["date"].dt.quarter
    df["weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["day"] = df["date"].dt.day
    df["is_payday"] = (df["day"] == 15).astype(int)
    df["is_month_end"] = (df["day"] == df["date"].dt.days_in_month).astype(int)

print("  Merging store metadata...")
store_features = stores.copy()
store_dummies = pd.get_dummies(store_features["type"], prefix="store_type")
store_features = pd.concat([store_features, store_dummies], axis=1)
store_features.drop("type", axis=1, inplace=True)
train = train.merge(store_features, on="store_nbr", how="left")
test = test.merge(store_features, on="store_nbr", how="left")

print("  Processing oil prices...")
oil["dcoilwtico"] = oil["dcoilwtico"].fillna(method="ffill")
oil.rename(columns={"dcoilwtico": "oil_price"}, inplace=True)
oil_last = oil["oil_price"].iloc[-1]
for df in [train, test]:
    df["oil_price"] = df["date"].map(oil.set_index("date")["oil_price"])
    df["oil_price"] = df["oil_price"].fillna(oil_last)
oil["oil_price_change"] = oil["oil_price"].diff().fillna(0)
for df in [train, test]:
    df["oil_price_change"] = df["date"].map(oil.set_index("date")["oil_price_change"])
    df["oil_price_change"] = df["oil_price_change"].fillna(0)

print("  Processing holidays...")
holiday_dates = set(holidays["date"].dropna().unique())
holiday_types = holidays.groupby("date")["type"].apply(lambda x: "|".join(sorted(x))).reset_index()
holiday_locale = holidays.groupby("date")["locale"].apply(lambda x: "|".join(sorted(x))).reset_index()
holiday_transferred = holidays.groupby("date")["transferred"].any().reset_index()
holiday_transferred.rename(columns={"transferred": "is_transferred"}, inplace=True)
holiday_features = holiday_types.merge(holiday_locale, on="date", how="left")
holiday_features = holiday_features.merge(holiday_transferred, on="date", how="left")
holiday_features["is_national_holiday"] = holiday_features["locale"].str.contains("National", na=False).astype(int)
holiday_features["is_local_holiday"] = holiday_features["locale"].str.contains("Local", na=False).astype(int)
holiday_features["is_regional_holiday"] = holiday_features["locale"].str.contains("Regional", na=False).astype(int)
holiday_features["is_event"] = holiday_features["type"].str.contains("Event", na=False).astype(int)
holiday_features["is_workday"] = holiday_features["type"].str.contains("Work Day", na=False).astype(int)
holiday_features["is_additional"] = holiday_features["type"].str.contains("Additional", na=False).astype(int)
holiday_features["is_bridge"] = holiday_features["type"].str.contains("Bridge", na=False).astype(int)
holiday_features["is_transfer"] = holiday_features["type"].str.contains("Transfer", na=False).astype(int)
hol_cols = ["is_transferred", "is_national_holiday", "is_local_holiday",
            "is_regional_holiday", "is_event", "is_workday", "is_additional",
            "is_bridge", "is_transfer"]

for df in [train, test]:
    df["is_holiday"] = df["date"].isin(holiday_dates).astype(int)
    df = df.merge(holiday_features[["date"] + hol_cols], on="date", how="left")
    for col in hol_cols:
        df[col] = df[col].fillna(0).astype(int)

print("  Processing transactions...")
daily_trans = trans.groupby(["date", "store_nbr"])["transactions"].sum().reset_index()
train = train.merge(daily_trans, on=["date", "store_nbr"], how="left")
test = test.merge(daily_trans, on=["date", "store_nbr"], how="left")
store_avg_trans = trans.groupby("store_nbr")["transactions"].mean()
for df in [train, test]:
    df["transactions"] = df["transactions"].fillna(df["store_nbr"].map(store_avg_trans))
    df["transactions"] = df["transactions"].fillna(trans["transactions"].mean())

print("  Processing earthquake feature...")
quake_date = pd.Timestamp("2016-04-16")
for df in [train, test]:
    df["days_since_earthquake"] = (df["date"] - quake_date).dt.days
    df["post_earthquake"] = (df["date"] >= quake_date).astype(int)

print("  Encoding product families...")
family_avg = train.groupby("family")["sales"].mean().reset_index()
family_avg.rename(columns={"sales": "family_avg_sales"}, inplace=True)
train = train.merge(family_avg, on="family", how="left")
test = test.merge(family_avg, on="family", how="left")
top_families = train.groupby("family")["sales"].sum().sort_values(ascending=False).head(15).index
family_dummies = pd.get_dummies(train["family"], prefix="family")
family_dummies = family_dummies[[c for c in family_dummies.columns if c.split("_", 1)[1] in top_families]]
family_cols = family_dummies.columns.tolist()
train = pd.concat([train, family_dummies], axis=1)
test_family_dummies = pd.get_dummies(test["family"], prefix="family")
for col in family_cols:
    test_family_dummies[col] = test_family_dummies[col].fillna(0)
test = pd.concat([test, test_family_dummies[family_cols].fillna(0)], axis=1)

print("  Creating lag features...")
train_sorted = train.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
test_sorted = test.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
all_data = pd.concat([train_sorted.assign(is_train=True), test_sorted.assign(is_train=False)], ignore_index=True)
all_data = all_data.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

for lag in [1, 2, 3, 7, 14, 28]:
    all_data["sales_lag_" + str(lag)] = all_data.groupby(["store_nbr", "family"])["sales"].shift(lag)

for window in [7, 14, 30]:
    cm = "sales_rolling_mean_" + str(window)
    cs = "sales_rolling_std_" + str(window)
    all_data[cm] = all_data.groupby(["store_nbr", "family"])["sales"].transform(
        lambda x, w=window: x.rolling(window=w, min_periods=1).mean().shift(1))
    all_data[cs] = all_data.groupby(["store_nbr", "family"])["sales"].transform(
        lambda x, w=window: x.rolling(window=w, min_periods=1).std().shift(1))

train_feat = all_data[all_data["is_train"]].copy()
test_feat = all_data[~all_data["is_train"]].copy()
lag_cols = [c for c in train_feat.columns if "lag" in c or "rolling" in c]
for col in lag_cols:
    train_feat[col] = train_feat[col].fillna(0)
    test_feat[col] = test_feat[col].fillna(0)
for lag in [1, 7]:
    cl = "promo_lag_" + str(lag)
    train_feat[cl] = train_feat.groupby(["store_nbr", "family"])["onpromotion"].shift(lag).fillna(0)
    test_feat[cl] = test_feat.groupby(["store_nbr", "family"])["onpromotion"].shift(lag).fillna(0)

print("  Feature engineering complete. Train: " + str(train_feat.shape) + ", Test: " + str(test_feat.shape))

print("\n[3] Defining feature columns...")
base_features = [
    "store_nbr", "dayofweek", "month", "year", "dayofyear", "quarter",
    "weekend", "day", "is_payday", "is_month_end",
    "cluster", "onpromotion",
    "oil_price", "oil_price_change",
    "is_holiday", "is_transferred", "is_national_holiday",
    "is_local_holiday", "is_regional_holiday",
    "is_event", "is_workday", "is_additional", "is_bridge", "is_transfer",
    "transactions", "days_since_earthquake", "post_earthquake",
    "family_avg_sales"
]
lag_features = [c for c in train_feat.columns if "lag_" in c or "rolling_" in c]
promo_features = [c for c in train_feat.columns if "promo_lag_" in c]
store_type_cols = [c for c in train_feat.columns if c.startswith("store_type_")]
family_cols_actual = [c for c in train_feat.columns if c.startswith("family_") and c not in ["family_avg_sales", "family_top15", "family"]]
features = base_features + lag_features + promo_features + store_type_cols + family_cols_actual
features = [f for f in features if f in train_feat.columns]
print("  Total features: " + str(len(features)))

print("\n[4] Splitting data (time-based)...")
max_date = train_feat["date"].max()
val_cutoff = max_date - pd.Timedelta(days=42)
X_train = train_feat[train_feat["date"] < val_cutoff]
X_val = train_feat[train_feat["date"] >= val_cutoff]
X_test = test_feat.copy()
y_train = np.log1p(X_train["sales"].values)
y_val = np.log1p(X_val["sales"].values)
y_train_raw = X_train["sales"].values
y_val_raw = X_val["sales"].values

print("  Train: " + str(X_train["date"].min().date()) + " ~ " + str(X_train["date"].max().date()))
print("  Val:   " + str(X_val["date"].min().date()) + " ~ " + str(X_val["date"].max().date()))
print("  Test:  " + str(X_test["date"].min().date()) + " ~ " + str(X_test["date"].max().date()))
print("  Rows: Train=" + str(len(X_train)) + ", Val=" + str(len(X_val)) + ", Test=" + str(len(X_test)))

X_train_mat = X_train[features].values
X_val_mat = X_val[features].values
X_test_mat = X_test[features].values

from sklearn.metrics import mean_squared_log_error

# ═══════════════════════════════════════
# 5. XGBoost Model
# ═══════════════════════════════════════
print("\n[5] Training XGBoost model...")
import xgboost as xgb

xgb_params = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 5,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0
}

dtrain = xgb.DMatrix(X_train_mat, label=y_train)
dval = xgb.DMatrix(X_val_mat, label=y_val)
dtest = xgb.DMatrix(X_test_mat)

xgb_model = xgb.train(
    xgb_params,
    dtrain,
    num_boost_round=500,
    evals=[(dval, "valid")],
    early_stopping_rounds=50,
    verbose_eval=50
)

y_val_pred_xgb = xgb_model.predict(dval)
val_rmsle_xgb = np.sqrt(mean_squared_log_error(np.expm1(y_val), np.maximum(np.expm1(y_val_pred_xgb), 0)))
y_train_pred_xgb = xgb_model.predict(dtrain)
train_rmsle_xgb = np.sqrt(mean_squared_log_error(np.expm1(y_train), np.maximum(np.expm1(y_train_pred_xgb), 0)))
print("  XGBoost Validation RMSLE: " + str(round(val_rmsle_xgb, 6)))
print("  XGBoost Train RMSLE: " + str(round(train_rmsle_xgb, 6)))

# XGBoost feature importance
xgb_importance = xgb_model.get_score(importance_type="gain")
xgb_imp_df = pd.DataFrame({
    "feature": list(xgb_importance.keys()),
    "importance": list(xgb_importance.values())
}).sort_values("importance", ascending=False).head(20)

print("\n  XGBoost Top 10 features:")
xgb_imp_names = {f: f for f in features}
for i, row in xgb_imp_df.head(10).iterrows():
    fid = row["feature"]
    try:
        fidx = int(fid.replace("f", ""))
        fname = features[fidx] if fidx < len(features) else fid
    except:
        fname = fid
    print("    " + fname + ": " + str(round(row["importance"], 1)))

# ═══════════════════════════════════════
# 6. Neural Network Model (MLP)
# ═══════════════════════════════════════
print("\n[6] Training Neural Network model...")

# Use a subset of data for faster training (last 1 year + validation period)
nn_cutoff = pd.Timestamp("2016-08-15")
X_train_nn = train_feat[train_feat["date"] >= nn_cutoff]
X_train_nn = pd.concat([X_train_nn, X_val], ignore_index=False)
X_train_nn = X_train_nn.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
y_train_nn = np.log1p(X_train_nn["sales"].values)

X_train_nn_mat = X_train_nn[features].values

# Standardize features for neural network
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_nn_scaled = scaler.fit_transform(X_train_nn_mat)
X_val_scaled = scaler.transform(X_val_mat)
X_test_scaled = scaler.transform(X_test_mat)

from sklearn.neural_network import MLPRegressor

nn_model = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64),
    activation="relu",
    solver="adam",
    alpha=0.001,
    batch_size=1024,
    learning_rate="adaptive",
    learning_rate_init=0.001,
    max_iter=100,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    verbose=False
)

nn_model.fit(X_train_nn_scaled, y_train_nn)

y_val_pred_nn = nn_model.predict(X_val_scaled)
val_rmsle_nn = np.sqrt(mean_squared_log_error(np.expm1(y_val), np.maximum(np.expm1(y_val_pred_nn), 0)))
y_train_pred_nn = nn_model.predict(X_train_nn_scaled[:len(y_train_nn)])
train_rmsle_nn = np.sqrt(mean_squared_log_error(np.expm1(y_train_nn), np.maximum(np.expm1(y_train_pred_nn), 0)))
print("  Neural Network Validation RMSLE: " + str(round(val_rmsle_nn, 6)))
print("  Neural Network Train RMSLE: " + str(round(train_rmsle_nn, 6)))

# ═══════════════════════════════════════
# 7. Model Comparison & Ensemble
# ═══════════════════════════════════════
print("\n[7] Model Comparison...")
print("\n  " + "=" * 50)
print("  Model               | Train RMSLE | Val RMSLE")
print("  " + "-" * 50)
print("  LightGBM (original) | 0.356457    | 0.374792")
print("  XGBoost             | " + str(round(train_rmsle_xgb, 6)) + "   | " + str(round(val_rmsle_xgb, 6)))
print("  Neural Network (MLP)| " + str(round(train_rmsle_nn, 6)) + "   | " + str(round(val_rmsle_nn, 6)))
print("  " + "=" * 50)

# Ensemble: simple average of all models (only use those that beat baseline)
best_val = min(val_rmsle_xgb, val_rmsle_nn, 0.374792)
best_model_name = "XGBoost" if val_rmsle_xgb == best_val else ("Neural Network" if val_rmsle_nn == best_val else "LightGBM")

print("\n  Best model: " + best_model_name + " (Val RMSLE: " + str(round(best_val, 6)) + ")")

# Use best model for test predictions
if best_model_name == "XGBoost":
    test_pred = np.maximum(np.expm1(xgb_model.predict(dtest)), 0)
    final_model_desc = "XGBoost (best)"
elif best_model_name == "Neural Network":
    test_pred = np.maximum(np.expm1(nn_model.predict(X_test_scaled)), 0)
    final_model_desc = "Neural Network MLP (best)"
else:
    # Could run LightGBM but it wasn't trained here - use XGBoost as fallback
    test_pred = np.maximum(np.expm1(xgb_model.predict(dtest)), 0)
    final_model_desc = "XGBoost (fallback)"

# ═══════════════════════════════════════
# 8. Create Ensemble predictions
# ═══════════════════════════════════════
print("\n[8] Creating ensemble predictions...")

# Ensemble: weighted average based on validation performance
lgb_val_rmsle = 0.374792  # from previous run

# Calculate weights (inverse of RMSLE)
weights = {}
if val_rmsle_xgb > 0:
    xgb_pred = np.maximum(np.expm1(xgb_model.predict(dtest)), 0)
    weights["xgb"] = 1.0 / val_rmsle_xgb
else:
    xgb_pred = None
    weights["xgb"] = 0

if val_rmsle_nn > 0:
    nn_pred = np.maximum(np.expm1(nn_model.predict(X_test_scaled)), 0)
    weights["nn"] = 1.0 / val_rmsle_nn
else:
    nn_pred = None
    weights["nn"] = 0

total_w = weights["xgb"] + weights["nn"]
if total_w > 0:
    ensemble_pred = (weights["xgb"] * xgb_pred + weights["nn"] * nn_pred) / total_w
    print("  Ensemble weights: XGB=" + str(round(weights["xgb"]/total_w, 3)) +
          ", NN=" + str(round(weights["nn"]/total_w, 3)))
else:
    ensemble_pred = xgb_pred

print("\n[9] Creating submission files...")

# Submission 1: Best individual model
submission = pd.read_csv(SS_PATH)
submission["sales"] = test_pred
best_sub_path = OUT_DIR + "\\submission_best.csv"
submission[["id", "sales"]].to_csv(best_sub_path, index=False)
print("  Best model submission saved: " + best_sub_path)
print("  Predictions: min=" + str(round(test_pred.min(), 2)) +
      ", mean=" + str(round(test_pred.mean(), 2)) +
      ", max=" + str(round(test_pred.max(), 2)))

# Submission 2: Ensemble
submission2 = pd.read_csv(SS_PATH)
submission2["sales"] = ensemble_pred
ensemble_sub_path = OUT_DIR + "\\submission_ensemble2.csv"
submission2[["id", "sales"]].to_csv(ensemble_sub_path, index=False)
print("\n  Ensemble submission saved: " + ensemble_sub_path)
print("  Predictions: min=" + str(round(ensemble_pred.min(), 2)) +
      ", mean=" + str(round(ensemble_pred.mean(), 2)) +
      ", max=" + str(round(ensemble_pred.max(), 2)))

# Save XGBoost model
xgb_model_path = TEMP + "\\xgb_model_store.txt"
xgb_model.save_model(xgb_model_path)
import shutil
shutil.copy2(xgb_model_path, OUT_DIR + "\\xgb_model.json")
print("\n  XGBoost model saved")

# Save comparison summary
comparison = pd.DataFrame({
    "Model": ["LightGBM", "XGBoost", "Neural Network (MLP)"],
    "Train_RMSLE": [0.356457, round(train_rmsle_xgb, 6), round(train_rmsle_nn, 6)],
    "Val_RMSLE": [0.374792, round(val_rmsle_xgb, 6), round(val_rmsle_nn, 6)]
})
comparison.to_csv(OUT_DIR + "\\model_comparison.csv", index=False, encoding="utf-8-sig")
print("\n  Comparison saved to: " + OUT_DIR + "\\model_comparison.csv")
print(comparison.to_string(index=False))

print("\n" + "=" * 60)
print("Model Improvement Complete!")
print("=" * 60)
