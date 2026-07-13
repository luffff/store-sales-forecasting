[README.md](https://github.com/user-attachments/files/29951870/README.md)
```
store-sales-forecasting/
├── scripts/
│   ├── 01_eda.py                 # 探索性数据分析与可视化
│   ├── 02_modeling.py            # 特征工程 + LightGBM 建模
│   └── 04_xgboost_final.py       # XGBoost 建模
├── figures/                      # EDA可视化图表（11张）
├── output/                       # 预测结果与模型
│   ├── submission_ensemble.csv   # 最终提交文件
│   ├── submission_xgboost.csv    # XGBoost 提交
│   ├── model_comparison_final.csv
│   └── xgb_model_final.json
├── 拓瑞项目/
│   ├── README.md
│   ├── 门店销售额时间序列预测.ipynb    # Jupyter Notebook
│   └── 门店销售额时间序列预测报告.docx  # 项目报告
├── README.md
└── .gitignore
```

---

## 核心发现

| 发现 | 详情 |
|------|------|
| 🚀 **促销提升618.9%** | 有促销时平均销售额 1,137.69 vs 无促销 158.25 |
| 📅 **发薪日效应** | 每月15日和月底销售额显著增长（厄瓜多尔发薪制度） |
| 📊 **周末销售高峰** | 周六为销售额最高的日子 |
| 🌍 **地震影响** | 2016年7.8级地震后，两周内销售额上升16.4% |

---

## 模型性能

| 模型 | 验证集 RMSLE | 参数 |
|------|-------------|------|
| **LightGBM** | **0.374792** | num_leaves=63, lr=0.05, 500 rounds |
| XGBoost | 0.377227 | max_depth=6, lr=0.1, 300 rounds, hist |
| Ensemble | ~0.374 | 加权平均（LGB + XGB） |

### Top 5 特征重要性

1. `sales_rolling_mean_7` — 7天滚动均值
2. `sales_rolling_mean_14` — 14天滚动均值
3. `sales_lag_1` — 前一天销售额
4. `sales_lag_7` — 前一周销售额
5. `dayofyear` — 一年中的第几天（季节性）

---

## 快速运行

```bash
# 安装依赖
pip install pandas numpy lightgbm xgboost scikit-learn matplotlib seaborn

# 运行EDA
python scripts/01_eda.py

# 运行建模
python scripts/02_modeling.py

# 运行XGBoost
python scripts/04_xgboost_final.py
```

---

## 技术栈

- **语言：** Python 3.7+
- **建模：** LightGBM, XGBoost, Scikit-learn
- **数据处理：** Pandas, NumPy
- **可视化：** Matplotlib, Seaborn
- **评估指标：** RMSLE

---

## 许可证

MIT License
