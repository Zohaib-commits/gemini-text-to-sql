import os
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

DATA_DIR = Path(__file__).parent / "Data_CSV"

username = os.environ["MYSQL_USERNAME"]
password = quote_plus(os.environ["MYSQL_PASSWORD"])
host = os.environ.get("MYSQL_HOST", "127.0.0.1")
port = os.environ.get("MYSQL_PORT", "3306")
database = os.environ.get("MYSQL_DATABASE", "text_to_sql")

engine = create_engine(f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}")

for csv_path in sorted(DATA_DIR.glob("*.csv")):
    table_name = csv_path.stem.lower().replace(" ", "_").replace("-", "_")
    df = pd.read_csv(csv_path)
    df.to_sql(table_name, engine, if_exists="replace", index=False)
    print(f"loaded {csv_path.name} -> table `{table_name}` ({len(df)} rows)")

print("done")
