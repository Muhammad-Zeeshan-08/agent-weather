# to check API keys and other environment variables, run this script from the project root folder (where .env is located)
# basically there are 2 ways to do this: 1) run the script directly with python[called Quick One-Liner], or 2) make separate permanent file like this and run it with python, which is more organized and better for future maintenance.
import os
from dotenv import load_dotenv

load_dotenv()

required = [
    "OPENWEATHER_API_KEY",
    "AQICN_API_TOKEN",
    "HOPSWORKS_API_KEY",
    "HOPSWORKS_PROJECT_NAME",
]

for name in required:
    value = os.getenv(name)
    status = "SET" if value and value.strip() else "MISSING"
    print(f"{name}: {status}")