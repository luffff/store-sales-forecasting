import sys, os, gc, warnings
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
ROOT = "C:\\Users\\86183\\Documents\\门店销售额 - 时间序列预测"
OUT = ROOT + "\\output"
TMP = os.environ.get("TEMP", "C:\\temp")
print("=" * 60)
print("Store Sales - XGBoost Model")
print("=" * 60)
print("[1] Loading data...")
train = pd.read_csv(ROOT + "\\train.csv", parse_dates=["date"])
test = pd.read_csv(ROOT + "\\test.csv", parse_dates=["date"])
stores = pd.read_csv(ROOT + "\\stores.csv")
print("  train: " + str(len(train)) + ", test: " + str(len(test)))
for df in [train, test]:
    df["dow"] = df["date"].dt.dayofweek; df["mon"] = df["date"].dt.month
    df["yr"] = df["date"].dt.year; df["doy"] = df["date"].dt.dayofyear
    df["qtr"] = df["date"].dt.quarter; df["wknd"] = (df["dow"] >= 5).astype(int)
    df["day"] = df["date"].dt.day
    df["pay"] = ((df["day"] == 15) | (df["day"] == df["date"].dt.days_in_month)).astype(int)
train = train.merge(stores[["store_nbr","cluster"]], on="store_nbr", how="left")
test = test.merge(stores[["store_nbr","cluster"]], on="store_nbr", how="left")
oil = pd.read_csv(ROOT + "\\oil.csv", parse_dates=["date"])
oil["dcoilwtico"] = oil["dcoilwtico"].fillna(method="ffill")
oil_map = oil.set_index("date")["dcoilwtico"].to_dict()
oil_last = oil["dcoilwtico"].iloc[-1]
for df in [train, test]:
    df["oil"] = df["date"].map(oil_map).fillna(oil_last)
holidays = pd.read_csv(ROOT + "\\holidays_events.csv", parse_dates=["date"])
hol_set = set(holidays["date"].dropna().unique())
for df in [train, test]:
    df["hol"] = df["date"].isin(hol_set).astype(int)
trans = pd.read_csv(ROOT + "\\transactions.csv", parse_dates=["date"])
tran_map = trans.groupby(["date","store_nbr"])["transactions"].sum().to_dict()
tran_mean = trans["transactions"].mean()
store_tran_mean = trans.groupby("store_nbr")["transactions"].mean().to_dict()
def get_tran(r):
    key = (r["date"], r["store_nbr"])
    v = tran_map.get(key)
    if v is None:
        v = store_tran_mean.get(r["store_nbr"], tran_mean)
    return v
for df in [train, test]:
    df["tran"] = df.apply(get_tran, axis=1)
quake = pd.Timestamp("2016-04-16")
for df in [train, test]:
    df["quake"] = (df["date"] >= quake).astype(int)
fam_avg = train.groupby("family")["sales"].mean().to_dict()
for df in [train, test]:
    df["fa"] = df["family"].map(fam_avg).fillna(train["sales"].mean())
top_fam = train.groupby("family")["sales"].sum().sort_values(ascending=False).head(10).index.tolist()
for i, fam in enumerate(top_fam):
    col = "f" + str(i)
    train[col] = (train["family"] == fam).astype(int)
    test[col] = (test["family"] == fam).astype(int)
store_type = stores.set_index("store_nbr")["type"].to_dict()
for t in ["A","B","C","D","E"]:
    train["st"+t] = (train["store_nbr"].map(store_type) == t).astype(int)
    test["st"+t] = (test["store_nbr"].map(store_type) == t).astype(int)
print("  Creating lags...")
tmp = pd.concat([
    train.sort_values(["store_nbr","family","date"]).assign(tr=True),
    test.sort_values(["store_nbr","family","date"]).assign(tr=False)
], ignore_index=True).sort_values(["store_nbr","family","date"]).reset_index(drop=True)
grp = tmp.groupby(["store_nbr","family"])["sales"]
for lag in [1,2,3,7,14,28]:
    tmp["l"+str(lag)] = grp.shift(lag)
for w in [7,14,30]:
    tmp["r"+str(w)] = grp.transform(lambda x,ww=w: x.rolling(ww,1).mean().shift(1))
    tmp["rs"+str(w)] = grp.transform(lambda x,ww=w: x.rolling(ww,1).std().shift(1))
grp2 = tmp.groupby(["store_nbr","family"])["onpromotion"]
for lag in [1,7]:
    tmp["pl"+str(lag)] = grp2.shift(lag)
x_train = tmp[tmp["tr"]].copy()
x_test = tmp[~tmp["tr"]].copy()
del tmp, grp, grp2; gc.collect()
lag_cols = [c for c in x_train.columns if c[0] in ["l","r","p"]]
for col in lag_cols:
    x_train[col] = x_train[col].fillna(0)
    x_test[col] = x_test[col].fillna(0)
feat = (["dow","mon","yr","doy","qtr","wknd","day","pay","cluster","onpromotion","oil","hol","tran","quake","fa"] 
    + lag_cols + ["st"+t for t in ["A","B","C","D","E"]] + ["f"+str(i) for i in range(10)])
feat = [f for f in feat if f in x_train.columns]
print("  Features: " + str(len(feat)))
cut = x_train["date"].max() - pd.Timedelta(days=42)
x_tr = x_train[x_train["date"] < cut]
x_vl = x_train[x_train["date"] >= cut]
y_tr = np.log1p(x_tr["sales"].values).astype(np.float32)
y_vl = np.log1p(x_vl["sales"].values).astype(np.float32)
x_tm = x_tr[feat].values.astype(np.float32)
x_vm = x_vl[feat].values.astype(np.float32)
x_tem = x_test[feat].values.astype(np.float32)
del x_train, x_test, x_tr, x_vl, train, test; gc.collect()
print("  Train: " + str(len(x_tm)) + ", Val: " + str(len(x_vm)))
from sklearn.metrics import mean_squared_log_error
print("\n[2] XGBoost training...")
import xgboost as xgb
xb = xgb.XGBRegressor(objective="reg:squarederror", max_depth=6, learning_rate=0.1,
    n_estimators=300, subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
    random_state=42, n_jobs=-1, tree_method="hist",
    early_stopping_rounds=30, eval_metric="rmse")
xb.fit(x_tm, y_tr, eval_set=[(x_vm, y_vl)], verbose=50)
bi = xb.best_iteration
yv_x = xb.predict(x_vm, iteration_range=(0,bi+1))
vl_x = np.sqrt(mean_squared_log_error(np.expm1(y_vl), np.maximum(np.expm1(yv_x),0)))
yt_x = xb.predict(x_tm, iteration_range=(0,bi+1))
tr_x = np.sqrt(mean_squared_log_error(np.expm1(y_tr), np.maximum(np.expm1(yt_x),0)))
print("  XGB Val RMSLE: " + str(round(vl_x,6)))
print("\n[3] Making test predictions...")
x_te = np.maximum(np.expm1(xb.predict(x_tem, iteration_range=(0,bi+1))),0)
print("  Predictions: min=" + str(round(x_te.min(),2)) + ", mean=" + str(round(x_te.mean(),2)) + ", max=" + str(round(x_te.max(),2)))
print("\n[4] Comparison with LightGBM baseline:")
print("  LightGBM (original): 0.374792")
print("  XGBoost (new):       " + str(round(vl_x,6)))
if vl_x < 0.374792:
    imp = round((0.374792 - vl_x) / 0.374792 * 100, 2)
    print("  RMSLE improvement: " + str(imp) + "%  Best model!")
else:
    print("  XGBoost close to baseline")
print("\n[5] Saving results...")
ss = pd.read_csv(ROOT + "\\sample_submission.csv")
ss["sales"] = x_te
ss[["id","sales"]].to_csv(OUT + "\\submission_xgboost.csv", index=False)
print("  Submission saved")
# Save model
xb.save_model(TMP + "\\xgb_model_final.json")
import shutil
shutil.copy2(TMP + "\\xgb_model_final.json", OUT + "\\xgb_model_final.json")
print("  Model saved")
# Summary
pd.DataFrame({"Metric":["XGBoost Val RMSLE","LightGBM Val RMSLE","Improvement"],
    "Value":[round(vl_x,6),0.374792,
        str(round((0.374792-vl_x)/0.374792*100,2))+"%" if vl_x<0.374792 else "No improvement"]
}).to_csv(OUT + "\\xgb_summary.csv", index=False, encoding="utf-8-sig")
print("\n" + "=" * 60)
print("XGBoost Modeling Complete!")
print("=" * 60)
