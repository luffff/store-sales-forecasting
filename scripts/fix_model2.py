import sys, base64
sys.stdout.reconfigure(encoding="utf-8")
b64path = 'C:\\Users\\86183\\Documents\\\u95e8\u5e97\u9500\u552e\u989d - \u65f6\u95f4\u5e8f\u5217\u9884\u6d4b\\scripts\\02_code_b64.txt'
outpath = 'C:\\Users\\86183\\Documents\\\u95e8\u5e97\u9500\u552e\u989d - \u65f6\u95f4\u5e8f\u5217\u9884\u6d4b\\scripts\\02_modeling.py'
with open(b64path, "r", encoding="utf-8") as f:
    b64data = f.read().strip()
decoded = base64.b64decode(b64data).decode("utf-8")
# Fix model saving
decoded = decoded.replace(
    'model.save_model(OUT_DIR + "/lgb_model.txt")',
    'model_path = TEMP + "\\\\lgb_model_store.txt"\nmodel.save_model(model_path)\nimport shutil\nshutil.copy2(model_path, OUT_DIR + "\\\\lgb_model.txt")\nprint("  Model saved to: " + OUT_DIR + "\\\\lgb_model.txt")'
)
# Fix summary
decoded = decoded.replace(
    'summary.to_csv(OUT_DIR + "/model_summary.csv"',
    'summary.to_csv(OUT_DIR + "\\\\model_summary.csv"'
)
with open(outpath, "w", encoding="utf-8") as f:
    f.write(decoded)
print("Fixed. Length:", len(decoded))
