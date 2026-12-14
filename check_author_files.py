from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

A = Path('author_files')
print(sorted(p.name for p in (A / 'lgb_model_save').iterdir()))

oof = pd.read_csv(A / 'pub2_oof_df.csv', nrows=5)
print(oof.columns.tolist())
print(oof.head())