from azure.ai.ml import MLClient, command, Input
from azure.identity import InteractiveBrowserCredential

# 1. Connect to your workspace (a browser window opens to sign in)
ml_client = MLClient(
    credential=InteractiveBrowserCredential(tenant_id="dcc1ddf7-72c8-4950-910e-2e27283405ee"),
    subscription_id="7a2b260c-963f-428d-9bd3-505d079e5bb0",
    resource_group_name="rg-readmission-mlops",
    workspace_name="mlw-readmission",
)

# 2. Describe the job
job = command(
    code="./src",
    command="python train.py --training_data ${{inputs.training_data}} --reg_rate 0.01",
    inputs={
        "training_data": Input(type="uri_file", path="azureml:readmission-clean:1"),
    },
    environment="readmission-env:2",
    compute="cpu-cluster",
    display_name="train-readmission-v3",
    experiment_name="readmission-training",
)

# 3. Submit it
returned_job = ml_client.jobs.create_or_update(job)
print("Job submitted:", returned_job.studio_url)