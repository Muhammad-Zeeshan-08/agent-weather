"""Quick Hopsworks check: login + Feature Store access. Uses the same .env names as store.py.
Needed in .env:  HOPSWORKS_API_KEY   (and optionally HOPSWORKS_PROJECT_NAME, HOPSWORKS_HOST)"""
import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("HOPSWORKS_API_KEY")
project_name = os.getenv("HOPSWORKS_PROJECT_NAME")   # same name store.py uses
host = os.getenv("HOPSWORKS_HOST")                   # optional

if not api_key or not api_key.strip():
    raise ValueError("HOPSWORKS_API_KEY is missing from .env")

print("Configuration loaded successfully.")

login_args = {"api_key_value": api_key}
if project_name:
    login_args["project"] = project_name
if host:
    login_args["host"] = host

project = hopsworks.login(**login_args)
print("Hopsworks login successful!")

fs = project.get_feature_store()
print("Feature Store access successful!")
print("Hopsworks connection test passed.")