import sys
sys.stdout.reconfigure(encoding="utf-8")
path = "C:\\Users\\86183\\Documents\\门店销售额 - 时间序列预测\\scripts\\02_modeling.py"
with open(path, "r", encoding="utf-8") as f:
    content = f.read()
# Fix os reference: find and replace the bad line
old = 'tmp_path = os.path.join(os.environ.get("TEMP", "C:\\temp"), "lgb_model_store.txt")'
new = 'tmp_path = "C:\\Users\\86183\\AppData\\Local\\Temp\\lgb_model_store.txt"'
content = content.replace(old, new)
# Also fix the last os reference in the line
content = content.replace('print("  Also saving to: " + os.path.join(OUT_DIR, "lgb_model.txt"))', 'print("")')
with open(path, "w", encoding="utf-8") as f:
    f.write(content)
print("Fixed")
