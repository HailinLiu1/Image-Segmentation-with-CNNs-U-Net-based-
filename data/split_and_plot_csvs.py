import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import zipfile

# === 路径设置 ===
base_dir = Path("/home/hailin11/Cnn/project/data")
csv_dir = base_dir / "CSVs"

# === 读取 dataset.csv ===
dataset_path = csv_dir / "dataset.csv"
df = pd.read_csv(dataset_path)

# === 划分数据 ===
test_df = df[df["masks"].isna()]          # 50张无mask的测试集
trainval_df = df.dropna(subset=["masks"]) # 100张有mask的样本

train_df, val_df = train_test_split(trainval_df, test_size=0.2, random_state=42)

# === 保存为三个CSV ===
train_df.to_csv(csv_dir / "train.csv", index=False)
val_df.to_csv(csv_dir / "val.csv", index=False)
test_df.to_csv(csv_dir / "test.csv", index=False)

print(f"✅ 训练集: {len(train_df)} 张")
print(f"✅ 验证集: {len(val_df)} 张")
print(f"✅ 测试集: {len(test_df)} 张")

# === 生成柱状图 ===
counts = {
    "Train": len(train_df),
    "Validation": len(val_df),
    "Test": len(test_df)
}

plt.bar(counts.keys(), counts.values())
plt.title("Number of Samples in Each Dataset Split")
plt.ylabel("Count")
plt.xlabel("Dataset")
plt.tight_layout()
plt.savefig(csv_dir / "dataset_split_chart.png")  # 保存图像
plt.show()
print("✅ 柱状图已保存为 dataset_split_chart.png")

# === 打包为ZIP压缩包 ===
zip_name = csv_dir / "csv_files_groupX.zip"  # 把groupX改成你组号
with zipfile.ZipFile(zip_name, "w") as zipf:
    zipf.write(csv_dir / "dataset.csv", "dataset.csv")
    zipf.write(csv_dir / "train.csv", "train.csv")
    zipf.write(csv_dir / "val.csv", "val.csv")
    zipf.write(csv_dir / "test.csv", "test.csv")

print(f"✅ 已打包为 {zip_name}")
