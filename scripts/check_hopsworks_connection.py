import os
import hopsworks
from dotenv import load_dotenv

# Load environment variables from project root
load_dotenv()

# Read credentials without exposing the API key
api_key = os.getenv("HOPSWORKS_API_KEY")
host = os.getenv("HOPSWORKS_HOST")
project_name = os.getenv("HOPSWORKS_PROJECT")

# Validate required configuration
if not api_key:
    raise ValueError("HOPSWORKS_API_KEY is missing from .env")

if not host:
    raise ValueError("HOPSWORKS_HOST is missing from .env")

if not project_name:
    raise ValueError("HOPSWORKS_PROJECT is missing from .env")

print("Configuration loaded successfully.")

# Authenticate with Hopsworks
project = hopsworks.login(
    host=host,
    project=project_name,
    api_key_value=api_key,
    engine="python"
)

print("Hopsworks login successful!")

# Access the project's Feature Store
fs = project.get_feature_store()

print("Feature Store access successful!")
print("Hopsworks connection test passed.")
