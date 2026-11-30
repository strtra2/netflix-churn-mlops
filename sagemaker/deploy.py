"""Gate champion vs challenger + deploy ke SageMaker Endpoint (zero-downtime).

- Challenger = model package Approved terbaru di Model Registry.
- Champion   = model package yang sedang dilayani endpoint (disimpan di tag endpoint).
- Challenger menggantikan champion hanya jika ROC-AUC test lebih tinggi (seri -> F1).
- Endpoint di-update dengan endpoint config baru: SageMaker melakukan blue/green
  deployment sehingga endpoint tetap melayani request selama update.
"""
import argparse
import json
import time
from urllib.parse import urlparse

import boto3

MODEL_GROUP = "netflix-churn-models"
ENDPOINT = "netflix-churn-endpoint"
TAG = "ModelPackageArn"

sm = boto3.client("sagemaker")
s3 = boto3.client("s3")


def latest_approved() -> str | None:
    r = sm.list_model_packages(ModelPackageGroupName=MODEL_GROUP, ModelApprovalStatus="Approved",
                               SortBy="CreationTime", SortOrder="Descending", MaxResults=1)
    pk = r["ModelPackageSummaryList"]
    return pk[0]["ModelPackageArn"] if pk else None


def test_metrics(package_arn: str) -> dict:
    d = sm.describe_model_package(ModelPackageName=package_arn)
    uri = urlparse(d["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"])
    body = s3.get_object(Bucket=uri.netloc, Key=uri.path.lstrip("/"))["Body"].read()
    return json.loads(body)["test"]


def current_champion() -> str | None:
    try:
        arn = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointArn"]
    except sm.exceptions.ClientError:
        return None
    tags = {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=arn)["Tags"]}
    return tags.get(TAG)


def deploy(package_arn: str, role: str, instance: str) -> None:
    suffix = time.strftime("%Y%m%d-%H%M%S")
    model_name = f"netflix-churn-{suffix}"
    sm.create_model(ModelName=model_name, ExecutionRoleArn=role,
                    Containers=[{"ModelPackageName": package_arn}])
    cfg_name = f"netflix-churn-cfg-{suffix}"
    sm.create_endpoint_config(EndpointConfigName=cfg_name, ProductionVariants=[{
        "VariantName": "AllTraffic", "ModelName": model_name,
        "InitialInstanceCount": 1, "InstanceType": instance}])
    try:
        sm.describe_endpoint(EndpointName=ENDPOINT)
        sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=cfg_name)
        print("Update endpoint (blue/green, tanpa downtime)...")
    except sm.exceptions.ClientError:
        sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=cfg_name)
        print("Membuat endpoint baru...")
    sm.get_waiter("endpoint_in_service").wait(EndpointName=ENDPOINT)
    arn = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointArn"]
    sm.add_tags(ResourceArn=arn, Tags=[{"Key": TAG, "Value": package_arn}])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--instance-type", default="ml.t2.medium")
    a = ap.parse_args()

    challenger = latest_approved()
    if challenger is None:
        raise SystemExit("Belum ada model Approved di registry")
    champion = current_champion()
    if champion == challenger:
        print("Endpoint sudah memakai model terbaru")
        raise SystemExit(0)

    c = test_metrics(challenger)
    print("Challenger:", challenger, c)
    if champion:
        k = test_metrics(champion)
        print("Champion  :", champion, k)
        if (c["roc_auc"], c["f1"]) <= (k["roc_auc"], k["f1"]):
            print("Champion tetap dipakai, challenger tidak di-deploy")
            raise SystemExit(0)
    deploy(challenger, a.role, a.instance_type)
    print("Deploy selesai:", challenger)
