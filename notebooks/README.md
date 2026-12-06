# Notebook workflow

The project is intentionally reproducible from Python scripts so the same preprocessing is used by training and the Streamlit app. To explore interactively, create a notebook in this folder and import:

```python
import pandas as pd
from data_preprocessing import add_date_features, prepare_features
df = pd.read_csv("../dataset/water_consumption.csv", parse_dates=["Date"])
df = add_date_features(df)
df.head()
```

Run notebooks from the project root or adjust paths accordingly. Do not fit transformations on the full dataset before the chronological split.
