import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import warnings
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

import os as _os
TEMP = _os.environ.get("TEMP", "C:\\temp")
print("=" * 60)
print("Store Sales Forecasting - Feature Engineering and Modeling")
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

for df in [train, test]:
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

train = train.merge(oil, on="date", how="left")
test = test.merge(oil, on="date", how="left")

oil_last = oil["oil_price"].iloc[-1]
train["oil_price"] = train["oil_price"].fillna(oil_last)
test["oil_price"] = test["oil_price"].fillna(oil_last)

oil["oil_price_lag1"] = oil["oil_price"].shift(1)
oil["oil_price_change"] = oil["oil_price"] - oil["oil_price_lag1"]
oil.drop("oil_price_lag1", axis=1, inplace=True)

train = train.drop("oil_price", axis=1).merge(oil[["date", "oil_price", "oil_price_change"]], on="date", how="left")
test = test.drop("oil_price", axis=1).merge(oil[["date", "oil_price", "oil_price_change"]], on="date", how="left")
train["oil_price"] = train["oil_price"].fillna(oil_last)
test["oil_price"] = test["oil_price"].fillna(oil_last)
train["oil_price_change"] = train["oil_price_change"].fillna(0)
test["oil_price_change"] = test["oil_price_change"].fillna(0)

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

for df in [train, test]:
    df["is_holiday"] = df["date"].isin(holiday_dates).astype(int)

train = train.merge(holiday_features[["date", "is_transferred", "is_national_holiday",
                                              "is_local_holiday", "is_regional_holiday",
                                              "is_event", "is_workday", "is_additional", "is_bridge",
                                              "is_transfer"]], on="date", how="left")
test = test.merge(holiday_features[["date", "is_transferred", "is_national_holiday",
                                            "is_local_holiday", "is_regional_holiday",
                                            "is_event", "is_workday", "is_additional", "is_bridge",
                                            "is_transfer"]], on="date", how="left")

for col in ["is_transferred", "is_national_holiday", "is_local_holiday",
            "is_regional_holiday", "is_event", "is_workday", "is_additional",
            "is_bridge", "is_transfer"]:
    train[col] = train[col].fillna(0).astype(int)
    test[col] = test[col].fillna(0).astype(int)


print("  Processing transactions...")
daily_trans = trans.groupby(["date", "store_nbr"])["transactions"].sum().reset_index()
train = train.merge(daily_trans, on=["date", "store_nbr"], how="left")
test = test.merge(daily_trans, on=["date", "store_nbr"], how="left")

store_avg_trans = trans.groupby("store_nbr")["transactions"].mean().reset_index()
store_avg_trans.rename(columns={"transactions": "avg_transactions"}, inplace=True)

for df in [train, test]:
    df["transactions"] = df["transactions"].fillna(df["store_nbr"].map(store_avg_trans.set_index("store_nbr")["avg_transactions"]))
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
for df in [train, test]:
    df["family_top15"] = df["family"].apply(lambda x: x if x in top_families else "OTHER")

family_dummies = pd.get_dummies(train["family_top15"], prefix="family")
family_cols = family_dummies.columns.tolist()
train = pd.concat([train, family_dummies], axis=1)

test_family_dummies = pd.get_dummies(test["family_top15"], prefix="family")
for col in family_cols:
    if col not in test_family_dummies.columns:
        test_family_dummies[col] = 0
test = pd.concat([test, test_family_dummies[family_cols]], axis=1)

print("  Creating lag features...")
train_sorted = train.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
test_sorted = test.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

all_data = pd.concat([
    train_sorted.assign(is_train=True),
    test_sorted.assign(is_train=False)
], ignore_index=True)

all_data = all_data.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

for lag in [1, 2, 3, 7, 14, 28]:
    all_data["sales_lag_" + str(lag)] = all_data.groupby(["store_nbr", "family"])["sales"].shift(lag)

for window in [7, 14, 30]:
    col_mean = "sales_rolling_mean_" + str(window)
    col_std = "sales_rolling_std_" + str(window)
    all_data[col_mean] = all_data.groupby(["store_nbr", "family"])["sales"].transform(
        lambda x: x.rolling(window=window, min_periods=1).mean().shift(1))
    all_data[col_std] = all_data.groupby(["store_nbr", "family"])["sales"].transform(
        lambda x: x.rolling(window=window, min_periods=1).std().shift(1))

train_feat = all_data[all_data["is_train"]].copy()
test_feat = all_data[~all_data["is_train"]].copy()

lag_cols = [c for c in train_feat.columns if "lag" in c or "rolling" in c]
for col in lag_cols:
    train_feat[col] = train_feat[col].fillna(0)
    test_feat[col] = test_feat[col].fillna(0)

for lag in [1, 7]:
    train_feat["promo_lag_" + str(lag)] = train_feat.groupby(["store_nbr", "family"])["onpromotion"].shift(lag)
    test_feat["promo_lag_" + str(lag)] = test_feat.groupby(["store_nbr", "family"])["onpromotion"].shift(lag)
    train_feat["promo_lag_" + str(lag)] = train_feat["promo_lag_" + str(lag)].fillna(0)
    test_feat["promo_lag_" + str(lag)] = test_feat["promo_lag_" + str(lag)].fillna(0)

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
family_cols_actual = [c for c in train_feat.columns if c.startswith("family_") and c not in ["family_avg_sales", "family_top15"]]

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

print("  Train period: " + str(X_train["date"].min().date()) + " ~ " + str(X_train["date"].max().date()))
print("  Val period:   " + str(X_val["date"].min().date()) + " ~ " + str(X_val["date"].max().date()))
print("  Test period:  " + str(X_test["date"].min().date()) + " ~ " + str(X_test["date"].max().date()))
print("  Train rows: " + str(len(X_train)) + ", Val rows: " + str(len(X_val)) + ", Test rows: " + str(len(X_test)))

X_train_mat = X_train[features].values
X_val_mat = X_val[features].values
X_test_mat = X_test[features].values

print("\n[5] Training LightGBM model...")
import lightgbm as lgb
from sklearn.metrics import mean_squared_log_error

lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 5,
    "verbose": -1,
    "random_state": 42,
    "n_jobs": -1,
    "min_child_samples": 20
}

lgb_train = lgb.Dataset(X_train_mat, y_train)
lgb_val = lgb.Dataset(X_val_mat, y_val, reference=lgb_train)

model = lgb.train(
    lgb_params,
    lgb_train,
    valid_sets=[lgb_val],
    num_boost_round=500,
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
)

print("\n[6] Model evaluation...")
y_val_pred = model.predict(X_val_mat)
val_rmsle = np.sqrt(mean_squared_log_error(np.expm1(y_val), np.maximum(np.expm1(y_val_pred), 0)))
print("  Validation RMSLE: " + str(round(val_rmsle, 6)))

y_train_pred = model.predict(X_train_mat)
train_rmsle = np.sqrt(mean_squared_log_error(np.expm1(y_train), np.maximum(np.expm1(y_train_pred), 0)))
print("  Train RMSLE: " + str(round(train_rmsle, 6)))

print("\n[7] Feature importance...")
importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importance(importance_type="gain")
}).sort_values("importance", ascending=False).head(20)

print("  Top 20 features by importance:")
print(importance.to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 8))
importance_sorted = importance.sort_values("importance", ascending=True)
ax.barh(range(len(importance_sorted)), importance_sorted["importance"], color="steelblue", edgecolor="white")
ax.set_yticks(range(len(importance_sorted)))
ax.set_yticklabels(importance_sorted["feature"])
ax.set_title("Top 20 Feature Importance (Gain)")
ax.set_xlabel("Feature Importance")
plt.tight_layout()
plt.savefig(FIG_DIR + "/feature_importance.png", dpi=120)
plt.close()

importance.to_csv(OUT_DIR + "/feature_importance.csv", index=False, encoding="utf-8-sig")

print("\n[8] Making test predictions...")
test_pred = model.predict(X_test_mat)
test_pred = np.maximum(np.expm1(test_pred), 0)

print("\n[9] Creating submission file...")
submission = pd.read_csv(SS_PATH)
submission["sales"] = test_pred
submission[["id", "sales"]].to_csv(OUT_DIR + "/submission.csv", index=False)
print("  Submission saved")
print("  Predictions: min=" + str(round(test_pred.min(), 2)) + ", mean=" + str(round(test_pred.mean(), 2)) + ", max=" + str(round(test_pred.max(), 2)))

print("\n[10] Saving model...")
tmp_path = os.path.join(os.environ.get("TEMP", "C:\\temp"), "lgb_model_store.txt"); model.save_model(tmp_path); print("  Model saved to: " + tmp_path); print("")
print("  Model saved")

print("\n[11] Saving summary...")
summary = pd.DataFrame({
    "Metric": ["Train RMSLE", "Validation RMSLE", "Val Start Date", "Val End Date",
               "Test Start Date", "Test End Date", "Model", "Num Features",
               "Num Leaves", "Learning Rate", "Boosting Rounds"],
    "Value": [str(round(train_rmsle, 6)), str(round(val_rmsle, 6)), str(X_val["date"].min().date()), str(X_val["date"].max().date()),
              str(X_test["date"].min().date()), str(X_test["date"].max().date()),
              "LightGBM", str(len(features)), str(lgb_params["num_leaves"]),
              str(lgb_params["learning_rate"]), str(model.current_iteration())]
})
summary.to_csv(os.path.join(OUT_DIR, "model_summary.csv"), index=False, encoding="utf-8-sig")
print(summary.to_string(index=False))

print("\n===== Modeling Complete! =====")
print("All outputs saved to: " + OUT_DIR)

