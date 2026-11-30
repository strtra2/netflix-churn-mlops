"""Definisi + eksekusi Amazon SageMaker Pipeline (dipanggil dari GitHub Actions).

Alur:
  Processing (audit + split)  ->  Training RF  ┐
                                  Training XGB ┴->  Evaluation (pilih terbaik)
  ->  Condition (F1 val >= 0.85)  ->  Register ke Model Registry (Approved) | Fail

Pemakaian:
  python sagemaker/run_pipeline.py --role arn:aws:iam::<akun>:role/<SageMakerExecRole> [--wait]
"""
import argparse
import sys
from pathlib import Path

from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import load_config  # noqa: E402

PIPELINE_NAME = "netflix-churn-pipeline"
MODEL_GROUP = "netflix-churn-models"
SKLEARN_VERSION = "1.2-1"
SRC = str(ROOT)  # seluruh repo di-upload sebagai source_dir (src/, configs/, data/)


def build(role: str, session: PipelineSession) -> Pipeline:
    cfg = load_config()
    instance = ParameterString("InstanceType", default_value="ml.m5.large")
    min_f1 = ParameterFloat("MinF1", default_value=cfg["criteria"]["deploy_min_f1_val"])

    # 1. Data engineering: audit + split
    proc = FrameworkProcessor(estimator_cls=SKLearn, framework_version=SKLEARN_VERSION, role=role,
                              instance_type=instance, instance_count=1, sagemaker_session=session,
                              base_job_name="churn-preprocess")
    step_pre = ProcessingStep(
        name="AuditAndSplit",
        step_args=proc.run(
            code="sagemaker/steps/preprocess.py", source_dir=SRC,
            outputs=[ProcessingOutput(output_name=n, source=f"/opt/ml/processing/{n}")
                     for n in ("train", "val", "test", "audit")],
        ),
    )

    def out(step, name):
        return step.properties.ProcessingOutputConfig.Outputs[name].S3Output.S3Uri

    # 2. Training paralel: Random Forest & XGBoost
    train_steps = {}
    for name in ("random_forest", "xgboost"):
        est = SKLearn(entry_point="sagemaker/steps/train.py", source_dir=SRC,
                      framework_version=SKLEARN_VERSION, py_version="py3", role=role,
                      instance_type=instance, instance_count=1, sagemaker_session=session,
                      hyperparameters={"model-name": name}, base_job_name=f"churn-{name.replace('_', '-')}")
        train_steps[name] = TrainingStep(
            name=f"Train_{name}",
            step_args=est.fit({"train": TrainingInput(out(step_pre, "train")),
                               "val": TrainingInput(out(step_pre, "val"))}),
        )

    # 3. Evaluasi & pilih model terbaik
    evaluation = PropertyFile(name="Evaluation", output_name="evaluation", path="evaluation.json")
    eval_proc = FrameworkProcessor(estimator_cls=SKLearn, framework_version=SKLEARN_VERSION, role=role,
                                   instance_type=instance, instance_count=1, sagemaker_session=session,
                                   base_job_name="churn-evaluate")
    step_eval = ProcessingStep(
        name="EvaluateModels",
        step_args=eval_proc.run(
            code="sagemaker/steps/evaluate.py", source_dir=SRC,
            inputs=[
                *[ProcessingInput(source=s.properties.ModelArtifacts.S3ModelArtifacts,
                                  destination=f"/opt/ml/processing/model_{n}") for n, s in train_steps.items()],
                *[ProcessingInput(source=out(step_pre, n), destination=f"/opt/ml/processing/{n}")
                  for n in ("train", "val", "test")],
            ],
            outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation"),
                     ProcessingOutput(output_name="best", source="/opt/ml/processing/best")],
        ),
        property_files=[evaluation],
    )

    # 4. Register model terbaik (status Approved)
    best_uri = Join(on="/", values=[out(step_eval, "best"), "model.tar.gz"])
    model = SKLearnModel(model_data=best_uri, entry_point="sagemaker/steps/inference.py", source_dir=SRC,
                         framework_version=SKLEARN_VERSION, role=role, sagemaker_session=session)
    metrics = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=Join(on="/", values=[out(step_eval, "evaluation"), "evaluation.json"]),
        content_type="application/json"))
    step_register = ModelStep(
        name="RegisterBestModel",
        step_args=model.register(
            content_types=["application/json", "text/csv"], response_types=["application/json"],
            inference_instances=["ml.t2.medium", "ml.m5.large"], transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_GROUP, approval_status="Approved", model_metrics=metrics,
        ),
    )

    # 5. Condition step: F1 validation >= 0.85
    step_cond = ConditionStep(
        name="CheckF1",
        conditions=[ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name=step_eval.name, property_file=evaluation, json_path="val.f1"),
            right=min_f1)],
        if_steps=[step_register],
        else_steps=[FailStep(name="F1TooLow", error_message="F1 validation di bawah ambang, model tidak didaftarkan")],
    )

    return Pipeline(name=PIPELINE_NAME, parameters=[instance, min_f1],
                    steps=[step_pre, *train_steps.values(), step_eval, step_cond], sagemaker_session=session)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, help="ARN IAM role eksekusi SageMaker")
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()

    session = PipelineSession()
    pipeline = build(a.role, session)
    pipeline.upsert(role_arn=a.role)
    execution = pipeline.start()
    print("Execution:", execution.arn)
    if a.wait:
        execution.wait(delay=30, max_attempts=120)
        for s in execution.list_steps():
            print(f"{s['StepName']:<20} {s['StepStatus']}")
