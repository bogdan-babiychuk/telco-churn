#!/bin/bash
set -eu
cd "$(dirname "$0")"
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=True
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
exec .airflow-env/bin/airflow "$@"
