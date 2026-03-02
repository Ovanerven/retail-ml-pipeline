from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


dag = DAG(
    "daily_retrain_and_deploy",
    default_args=default_args,
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
)


mounts = [
    Mount(source="mlops_models", target="/app/models", type="volume"),
    Mount(source="mlops_artifacts", target="/app/artifacts", type="volume"),
]


build_features = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python -m src.main_training --build-features",
    image="mlops_retail:latest",
    network_mode="infra_default",
    task_id="build_features",
    mount_tmp_dir=False,
    mounts=mounts,
    dag=dag,
    )
    

train_model = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python -m src.main_training --train-model",
    image="mlops_retail:latest",
    network_mode="infra_default",
    task_id="train_model",
    mount_tmp_dir=False,
    mounts=mounts,
    dag=dag,
)


evaluate_model = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python -m src.main_training --evaluate-model",
    image="mlops_retail:latest",
    network_mode="infra_default",
    task_id="evaluate_model",
    mount_tmp_dir=False,
    mounts=mounts,
    dag=dag,
)


gate = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python -m src.main_training --gate",
    image="mlops_retail:latest",
    network_mode="infra_default",
    task_id="gate",
    mount_tmp_dir=False,
    mounts=mounts,
    dag=dag,
)


promote_model = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python -m src.main_training --promote-model",
    image="mlops_retail:latest",
    network_mode="infra_default",
    task_id="promote_model",
    mount_tmp_dir=False,
    mounts=mounts,
    dag=dag,
)


publish_metrics = DockerOperator(
    docker_url="unix://var/run/docker.sock",
    command="python -m src.main_training --publish-metrics",
    image="mlops_retail:latest",
    network_mode="infra_default",
    task_id="publish_metrics",
    mount_tmp_dir=False,
    mounts=mounts,
    dag=dag,
)


build_features >> train_model >> evaluate_model >> gate >> promote_model >> publish_metrics
