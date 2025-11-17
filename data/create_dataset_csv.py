import os
import pandas as pd
from pathlib import Path

base_dir = Path("data")             
xrays_dir = base_dir / "xrays"      
masks_dir = base_dir / "masks"      
csv_dir = base_dir / "CSVs"        
csv_dir.mkdir(parents=True, exist_ok=True) 

xray_files = sorted([f for f in xrays_dir.glob("*") if f.suffix.lower() in [".png", ".jpg", ".jpeg"]])

records = []
for xray_path in xray_files:
    mask_path = masks_dir / xray_path.name
    if mask_path.exists():
        records.append({"xrays": str(xray_path), "masks": str(mask_path)})
    else:
        records.append({"xrays": str(xray_path), "masks": None})

df = pd.DataFrame(records)
df.to_csv(csv_dir / "dataset.csv", index=False)
print(f"✅ creat dataset.csv， {len(df)} ")
print(df.head())
