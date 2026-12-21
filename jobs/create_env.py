from azure.ai.ml import MLClient
from azure.ai.ml.entities import Environment
from azure.identity import InteractiveBrowserCredential

ml_client = MLClient(
    credential=InteractiveBrowserCredential(tenant_id="dcc1ddf7-72c8-4950-910e-2e27283405ee"),
    subscription_id="7a2b260c-963f-428d-9bd3-505d079e5bb0",
    resource_group_name="rg-readmission-mlops",
    workspace_name="mlw-readmission",
)

env = Environment(
    name="readmission-env",
    version="2",
    image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",   # base image
    conda_file="environment/conda.yml",                                  # your packing list
    description="Python 3.11 with pandas, scikit-learn, mlflow, azureml-mlflow",
)

ml_client.environments.create_or_update(env)
print("Environment readmission-env:2 created")