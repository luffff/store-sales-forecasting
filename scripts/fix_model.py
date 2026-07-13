import base64, sys
sys.stdout.reconfigure(encoding="utf-8")
b64path = r"C:\Users\86183\Documents\门店销售额 - 时间序列预测\scripts\02_code_b64.txt"
outpath = r"C:\Users\86183\Documents\门店销售额 - 时间序列预测\scripts\02_modeling.py"
with open(b64path, "r", encoding="utf-8") as f:
    b64data = f.read().strip()
decoded = base64.b64decode(b64data).decode("utf-8")
# Fix model saving
old = 'model.save_model(OUT_DIR + "/lgb_model.txt")'
new = 'model_path = TEMP + "\\\\lgb_model_store.txt"\nmodel.save_model(model_path)\nimport shutil\nshutil.copy2(model_path, OUT_DIR + "\\\\lgb_model.txt")\nprint("  Model saved to: " + OUT_DIR + "\\\\lgb_model.txt")'
decoded = decoded.replace(old, new)
# Fix summary
decoded = decoded.replace('summary.to_csv(OUT_DIR + "/model_summary.csv"', 'summary.to_csv(OUT_DIR + "\\\\model_summary.csv"')
with open(outpath, "w", encoding="utf-8") as f:
    f.write(decoded)
print("Fixed. Length:", len(decoded))
