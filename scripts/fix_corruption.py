import sys
sys.stdout.reconfigure(encoding="utf-8")
path = r"C:\Users\86183\Documents\门店销售额 - 时间序列预测\scripts\02_modeling.py"
with open(path, "r", encoding="utf-8") as f:
    content = f.read()

# Fix the backtick-n corruption from earlier PowerShell edit
content = content.replace('import os as _os`nTEMP = _os.environ.get("TEMP", "C:\\temp")`nprint("=" * 60)', 'import os as _os\nTEMP = _os.environ.get("TEMP", "C:\\temp")\nprint("=" * 60)')

# Remove TEMP line that might have been injected twice
lines = content.split("\n")
unique_lines = []
seen_temp = False
for l in lines:
    if l.startswith("TEMP = _os") and seen_temp:
        continue
    if l.startswith("TEMP = _os"):
        seen_temp = True
    unique_lines.append(l)
content = "\n".join(unique_lines)

# Fix: remove extra TEMP import
while "os as _os" in content:
    idx = content.index("os as _os")
    ahead = content[idx+9:idx+15]
    if ahead not in ["\nTEMP =", ".\nenviro"] and "print" not in content[idx:idx+30]:
        # find the complete line
        start = content.rfind("\n", 0, idx) + 1
        end = content.find("\n", idx)
        line = content[start:end]
        if "import os as _os" in line and "TEM" in content[end:end+30]:
            pass  # keep this
        elif "import os as _os" in line and "print" not in content[end:end+10]:
            # duplicate
            content = content[:start] + content[end+1:]
            continue
    break

with open(path, "w", encoding="utf-8") as f:
    f.write(content)
print("Fixed. Lines:", len(content.split("\n")))
