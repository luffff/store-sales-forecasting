import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 全局路径配置
ROOT = r"C:\Users\86183\Documents\门店销售额 - 时间序列预测"
TRAIN_PATH = ROOT + "\\train.csv"
STORES_PATH = ROOT + "\\stores.csv"
OIL_PATH = ROOT + "\\oil.csv"
HOLIDAYS_PATH = ROOT + "\\holidays_events.csv"
TRANS_PATH = ROOT + "\\transactions.csv"
TEST_PATH = ROOT + "\\test.csv"
FIG_DIR = ROOT + "\\figures"

print("=" * 60)
print("Store Sales Time Series Forecasting - EDA")
print("=" * 60)

# 1. 加载数据
print("\n[1] Loading datasets...")
train = pd.read_csv(TRAIN_PATH, parse_dates=['date'])
stores = pd.read_csv(STORES_PATH)
oil = pd.read_csv(OIL_PATH, parse_dates=['date'])
holidays = pd.read_csv(HOLIDAYS_PATH, parse_dates=['date'])
trans = pd.read_csv(TRANS_PATH, parse_dates=['date'])
test = pd.read_csv(TEST_PATH, parse_dates=['date'])

print("  train:          {}, date {} ~ {}".format(train.shape, train['date'].min(), train['date'].max()))
print("  stores:         {}".format(stores.shape))
print("  oil:            {}".format(oil.shape))
print("  holidays:       {}".format(holidays.shape))
print("  transactions:   {}".format(trans.shape))
print("  test:           {}, date {} ~ {}".format(test.shape, test['date'].min(), test['date'].max()))

# 2. 检查缺失值
print("\n[2] Missing values:")
for name, df in [('train', train), ('stores', stores), ('oil', oil),
                  ('holidays', holidays), ('trans', trans), ('test', test)]:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print("  {}: {}".format(name, missing.to_dict()))
    else:
        print("  {}: None".format(name))

# 3. 目标变量分布
print("\n[3] Sales distribution analysis...")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].hist(train['sales'], bins=100, edgecolor='white', color='steelblue')
axes[0].set_title('Sales Distribution (raw)')
axes[0].set_xlabel('Sales')
axes[0].set_ylabel('Frequency')
axes[0].axvline(train['sales'].median(), color='red', ls='--', label='Median={:.1f}'.format(train['sales'].median()))
axes[0].legend()

log_sales = np.log1p(train['sales'])
axes[1].hist(log_sales, bins=100, edgecolor='white', color='coral')
axes[1].set_title('log(1 + Sales) Distribution')
axes[1].set_xlabel('log(1 + Sales)')

zero_pct = (train['sales'] == 0).mean() * 100
nonzero_sales = train[train['sales'] > 0]['sales']
axes[2].hist(nonzero_sales, bins=80, edgecolor='white', color='forestgreen')
axes[2].set_title('Sales > 0 Only (Zeros: {:.1f}%)'.format(zero_pct))
axes[2].set_xlabel('Sales (non-zero)')

plt.tight_layout()
plt.savefig(FIG_DIR + '/sales_distribution.png', dpi=120)
plt.close()
print("  Zeros: {:.2f}%  |  Mean: {:.2f}  |  Median: {:.2f}".format(zero_pct, train['sales'].mean(), train['sales'].median()))

# 4. 每日总销售额趋势
print("\n[4] Daily total sales trend...")
daily_sales = train.groupby('date')['sales'].sum().reset_index()

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(daily_sales['date'], daily_sales['sales'], color='steelblue', linewidth=0.8, alpha=0.7)
daily_sales['rolling_90d'] = daily_sales['sales'].rolling(window=90, center=True).mean()
ax.plot(daily_sales['date'], daily_sales['rolling_90d'], color='red', linewidth=1.5, label='90-day rolling mean')
ax.set_title('Daily Total Sales Trend (2013-2017)')
ax.set_xlabel('Date')
ax.set_ylabel('Total Sales')
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + '/daily_sales_trend.png', dpi=120)
plt.close()

# 5. 星期模式
print("\n[5] Weekly pattern analysis...")
train['dayofweek'] = train['date'].dt.dayofweek
train['month'] = train['date'].dt.month
train['year'] = train['date'].dt.year

dow_sales = train.groupby('dayofweek')['sales'].mean()
dow_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

axes[0].bar(dow_sales.index, dow_sales.values, color='steelblue', edgecolor='white')
axes[0].set_xticks(range(7))
axes[0].set_xticklabels(dow_labels)
axes[0].set_title('Average Sales by Day of Week')
axes[0].set_xlabel('Day of Week')
axes[0].set_ylabel('Avg Sales')

pivot = train.pivot_table(values='sales', index='dayofweek', columns='month', aggfunc='mean')
sns.heatmap(pivot, ax=axes[1], cmap='YlOrRd', annot=False, fmt='.0f',
            xticklabels=range(1, 13), yticklabels=dow_labels)
axes[1].set_title('Avg Sales: Day of Week x Month')
axes[1].set_xlabel('Month')
axes[1].set_ylabel('Day of Week')

plt.tight_layout()
plt.savefig(FIG_DIR + '/weekly_pattern.png', dpi=120)
plt.close()

# 6. 月度 + 年度模式
print("\n[6] Monthly & yearly patterns...")
monthly_sales = train.groupby(['year', 'month'])['sales'].sum().reset_index()

fig, ax = plt.subplots(figsize=(14, 4.5))
for yr in monthly_sales['year'].unique():
    sub = monthly_sales[monthly_sales['year'] == yr]
    ax.plot(sub['month'], sub['sales'], marker='o', label=str(yr), linewidth=1.5)
ax.set_title('Monthly Total Sales by Year')
ax.set_xlabel('Month')
ax.set_ylabel('Total Sales')
ax.set_xticks(range(1, 13))
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + '/monthly_sales_by_year.png', dpi=120)
plt.close()

# 7. 门店分析
print("\n[7] Store analysis...")
train_stores = train.merge(stores, on='store_nbr', how='left')
store_sales = train_stores.groupby('store_nbr').agg(
    avg_sales=('sales', 'mean'),
    total_sales=('sales', 'sum'),
    store_type=('type', 'first'),
    city=('city', 'first'),
    cluster=('cluster', 'first')
).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].bar(store_sales['store_nbr'], store_sales['avg_sales'], color='steelblue', edgecolor='white', linewidth=0.3)
axes[0].set_title('Average Sales by Store')
axes[0].set_xlabel('Store Number')
axes[0].set_ylabel('Avg Sales')

type_order = store_sales.groupby('store_type')['avg_sales'].mean().sort_values(ascending=False).index
sns.boxplot(data=store_sales, x='store_type', y='avg_sales', order=type_order, ax=axes[1], palette='Set2')
axes[1].set_title('Sales by Store Type')
axes[1].set_xlabel('Store Type')

cluster_order = store_sales.groupby('cluster')['avg_sales'].mean().sort_values(ascending=False).index
sns.boxplot(data=store_sales, x='cluster', y='avg_sales', order=cluster_order, ax=axes[2], palette='Set3')
axes[2].set_title('Sales by Store Cluster')
axes[2].set_xlabel('Cluster')

plt.tight_layout()
plt.savefig(FIG_DIR + '/store_analysis.png', dpi=120)
plt.close()

print("  Store types: {}".format(sorted(store_sales['store_type'].unique())))
print("  Store clusters: {}".format(sorted(store_sales['cluster'].unique())))
print("  Top store: #{} ({:.1f})".format(store_sales.loc[store_sales['avg_sales'].idxmax(), 'store_nbr'], store_sales['avg_sales'].max()))
print("  Bottom store: #{} ({:.1f})".format(store_sales.loc[store_sales['avg_sales'].idxmin(), 'store_nbr'], store_sales['avg_sales'].min()))

# 8. 产品品类分析
print("\n[8] Product family analysis...")
family_sales = train.groupby('family')['sales'].agg(['mean', 'sum', 'count']).reset_index()
family_sales = family_sales.sort_values('mean', ascending=False)

fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(family_sales)))
ax.barh(range(len(family_sales)), family_sales['mean'], color=colors, edgecolor='white')
ax.set_yticks(range(len(family_sales)))
ax.set_yticklabels(family_sales['family'])
ax.set_title('Average Sales by Product Family')
ax.set_xlabel('Avg Sales')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG_DIR + '/family_sales.png', dpi=120)
plt.close()

print("  Top 5 families: {}".format(family_sales['family'].head(5).tolist()))
print("  Bottom 5 families: {}".format(family_sales['family'].tail(5).tolist()))

# 9. 促销影响
print("\n[9] Promotion impact analysis...")
train['has_promo'] = train['onpromotion'] > 0
promo_stats = train.groupby('has_promo')['sales'].agg(['mean', 'median', 'count'])
print("  No promo - avg: {:.2f}, count: {}".format(promo_stats.loc[False, 'mean'], promo_stats.loc[False, 'count']))
print("  With promo - avg: {:.2f}, count: {}".format(promo_stats.loc[True, 'mean'], promo_stats.loc[True, 'count']))
lift = (promo_stats.loc[True, 'mean'] / promo_stats.loc[False, 'mean'] - 1) * 100
print("  Lift: {:.1f}%".format(lift))

fig, ax = plt.subplots(figsize=(10, 4))
promo_daily = train.groupby(['date', 'has_promo'])['sales'].mean().reset_index()
sns.lineplot(data=promo_daily, x='date', y='sales', hue='has_promo', ax=ax, linewidth=0.6, alpha=0.7)
ax.set_title('Daily Avg Sales: Promoted vs Non-promoted Items')
ax.set_xlabel('Date')
ax.set_ylabel('Avg Sales')
plt.tight_layout()
plt.savefig(FIG_DIR + '/promotion_impact.png', dpi=120)
plt.close()

# 10. 节假日影响
print("\n[10] Holiday effect analysis...")
train['is_holiday'] = train['date'].isin(holidays['date'])
holiday_effect = train.groupby('is_holiday')['sales'].mean()
print("  Non-holiday avg: {:.2f}".format(holiday_effect[False]))
print("  Holiday avg: {:.2f}".format(holiday_effect[True]))
print("  Difference: {:.1f}%".format((holiday_effect[True] / holiday_effect[False] - 1) * 100))

# 11. 油价趋势
print("\n[11] Oil price trend...")
oil_clean = oil.dropna(subset=['dcoilwtico'])

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(oil_clean['date'], oil_clean['dcoilwtico'], color='darkorange', linewidth=0.8)
ax.set_title('Daily Oil Price (dcoilwtico)')
ax.set_xlabel('Date')
ax.set_ylabel('Price ($)')
plt.tight_layout()
plt.savefig(FIG_DIR + '/oil_price_trend.png', dpi=120)
plt.close()

# 12. 地震影响
print("\n[12] Earthquake effect (2016-04-16)...")
quake_date = pd.Timestamp('2016-04-16')
pre_quake = train[(train['date'] >= quake_date - pd.Timedelta(days=14)) & (train['date'] < quake_date)]['sales'].mean()
post_quake = train[(train['date'] >= quake_date) & (train['date'] < quake_date + pd.Timedelta(days=14))]['sales'].mean()
print("  Pre-quake (2w before): {:.2f}".format(pre_quake))
print("  Post-quake (2w after): {:.2f}".format(post_quake))
print("  Change: {:.1f}%".format((post_quake / pre_quake - 1) * 100))

# 13. 交易量分析
print("\n[13] Transactions analysis...")
trans_stores = trans.merge(stores[['store_nbr', 'type', 'city']], on='store_nbr', how='left')
trans_by_type = trans_stores.groupby(['type', 'date'])['transactions'].sum().reset_index()

fig, ax = plt.subplots(figsize=(14, 4))
for t in trans_by_type['type'].unique():
    sub = trans_by_type[trans_by_type['type'] == t]
    ax.plot(sub['date'], sub['transactions'], label='Type {}'.format(t), linewidth=0.8, alpha=0.8)
ax.set_title('Daily Transactions by Store Type')
ax.set_xlabel('Date')
ax.set_ylabel('Total Transactions')
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + '/transactions_by_type.png', dpi=120)
plt.close()

# 14. Top品类时间序列
print("\n[14] Top family time series...")
top6 = family_sales.head(6)['family'].tolist()
fig, axes = plt.subplots(3, 2, figsize=(16, 10))
axes = axes.flatten()
for i, fam in enumerate(top6):
    sub = train[train['family'] == fam].groupby('date')['sales'].sum().reset_index()
    axes[i].plot(sub['date'], sub['sales'], linewidth=0.7, color='steelblue')
    axes[i].set_title('Family: {}'.format(fam))
    axes[i].set_xlabel('')
    axes[i].set_ylabel('Sales')
plt.tight_layout()
plt.savefig(FIG_DIR + '/top_families_timeseries.png', dpi=120)
plt.close()

print("\n===== EDA Complete! =====")
print("All figures saved to: {}".format(FIG_DIR))
