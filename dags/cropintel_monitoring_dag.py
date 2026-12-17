"""Schedule and order the full farm-monitoring workflow.

Inputs
------
Existing Airflow environment and the scripts under CROPINTEL_HOME/src.

Outputs
-------
Validated data, HTML dashboards, an optional email-delivery attempt and a WhatsApp sending list.

Execution
---------
Airflow starts the DAG every day at 06:00 UTC. Each farm gets a dashboard every 14 days, counted from its contract start date, so a run only works on the farms whose turn is that day (contracts.py --select-monitoring). A day with no farm due stops after the first task. A run started by hand covers every active farm with monitoring. The DAG ID keeps the name cropintel_weekly_monitoring so its run history stays. Historical performance runs in its own monthly DAG. The email task waits for the dashboards and logs delivery failures without failing monitoring.

Implementation notes
--------------------
CropIntel pipeline: validate, extract, transform, verify and report, for the farms due that day.
"""

from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import pendulum
from airflow.sdk import dag, task


HOME = Path(
    os.getenv("CROPINTEL_HOME", "/opt/airflow/cropintel")
)

SRC = HOME / "src"
# The farms of this run, written by the first task and read by every script
# through farm_loader.load_farms (CROPINTEL_RUN_FARMS).
RUN_FARMS = HOME / "outputs" / "processed" / "run_farms.json"


def run_script(script_name, *args):
    """Run one CropIntel Python script with immediate log output."""

    script_path = SRC / script_name

    print(f"Starting {script_name}", flush=True)

    subprocess.run(
        [sys.executable, "-u", str(script_path), *args],
        check=True,
        env=dict(os.environ, CROPINTEL_RUN_FARMS=str(RUN_FARMS)),
        timeout=60 * 60 * 2,
    )

    print(f"Finished {script_name}", flush=True)


@dag(
    dag_id="cropintel_weekly_monitoring",
    description="CropIntel farm monitoring, each farm every 14 days from its contract start",
    # Every day at 06:00 UTC; select_due_farms keeps only the farms whose
    # 14-day turn is today. Each run checks the actual Sentinel-1 and
    # Sentinel-2 acquisition dates before claiming a fresh observation.
    schedule="0 6 * * *",
    start_date=pendulum.datetime(2026, 1, 1, 6, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=10),
        "execution_timeout": timedelta(hours=2),
    },
    tags=[
        "cropintel",
        "ghana",
        "earth-engine",
        "monitoring-every-14-days",
    ],
)
def cropintel_monitoring():
    """Define the ordered weekly monitoring workflow and its dependencies."""

    @task.short_circuit
    def has_active_contracts(**context):
        """Choose the farms of this run: those whose 14-day turn, counted from
        the contract start date, is today. A run started by hand takes every
        active farm with monitoring. Skip cleanly when there is none."""
        run = context.get("dag_run")
        manual = run is not None and str(getattr(run, "run_type", "")).lower().endswith("manual")
        command = [sys.executable, str(SRC / "contracts.py"), "--select-monitoring", str(RUN_FARMS)]
        result = subprocess.run(command + (["--all"] if manual else []),
                                env=os.environ.copy(), timeout=60)
        if result.returncode == 3:
            return False
        result.check_returncode()
        return True

    @task
    def validate_inputs():
        """Validate the farm registry, polygon files and optional field records."""
        run_script("validate_inputs.py")

    @task
    def validate_environment():
        """Confirm that the configured Google Earth Engine project is accessible."""
        run_script("validate_environment.py")

    @task
    def capture_run_datetime():
        """Capture one actual UTC execution time for the complete report."""
        run_datetime = pendulum.now("UTC").isoformat()
        print(f"CropIntel report reference time: {run_datetime}", flush=True)
        return run_datetime

    @task
    def extract_s2_regional(run_datetime: str):
        """Extract Sentinel-2 from public COGs instead of Earth Engine.

        Runs only when CROPINTEL_S2_SOURCE is "stac". In "gee" mode it does
        nothing, because extract_data.py then computes Sentinel-2 itself and
        running both would make two scripts write the same rasters and the
        same clear-view state file.
        """
        # Read the same setting config.py uses. docker-compose.yaml sets it.
        source = os.getenv("CROPINTEL_S2_SOURCE", "gee").strip().lower()
        if source != "stac":
            # Earth Engine mode: finish successfully without doing anything,
            # so the downstream task still runs.
            print(
                f"CROPINTEL_S2_SOURCE is {source!r}; Sentinel-2 stays in "
                "extract_data.py (Earth Engine). Skipping.",
                flush=True,
            )
            return
        # Same run_datetime as extract_observed_data, so the newest history
        # window ends at the same moment in both scripts.
        run_script("extract_s2_regional.py", "--datetime", run_datetime)

    @task
    def extract_observed_data(run_datetime: str):
        """Extract observed satellite indicators for the actual report time."""
        run_script("extract_data.py", "--datetime", run_datetime)

    @task
    def extract_rain_forecast(run_datetime: str):
        """Extract the configured short-range rainfall forecast for every farm."""
        run_script(
            "extract_rain_forecast.py",
            "--datetime",
            run_datetime,
        )

    @task(retries=1)
    def extract_rain_forecast_ecmwf(run_datetime: str):
        """Extract the ECMWF 7-day rain forecast, shown beside GFS.

        Optional second model: a failure is logged and the run continues on
        GFS alone. Last run's file is removed first, so an old ECMWF forecast
        can never be reported as this week's.
        """
        stale = HOME / "outputs" / "raw" / "rain_forecast_daily_ecmwf.csv"
        stale.unlink(missing_ok=True)
        try:
            run_script("extract_rain_forecast_ecmwf.py", "--datetime", run_datetime)
        except Exception as error:
            stale.unlink(missing_ok=True)
            print(f"ECMWF forecast not available this run ({type(error).__name__}). "
                  "Reports show the GFS forecast only.", flush=True)

    @task
    def extract_climate_water(run_datetime: str):
        """Extract ERA5-Land temperature, heat and ET0 climate background."""
        run_script(
            "extract_climate_water.py",
            "--datetime",
            run_datetime,
        )

    @task
    def validate_raw_outputs():
        """Verify that all required raw extraction files were produced."""
        run_script("validate_outputs.py", "raw")

    @task
    def transform():
        """Transform raw observations into conservative monitoring indicators."""
        run_script("transform_data.py")

    @task
    def validate_processed_outputs():
        """Verify the processed tables required by the reporting scripts."""
        run_script("validate_outputs.py", "processed")

    @task
    def create_dashboard():
        """Build the portfolio dashboard and one HTML dashboard per farm.

        Replaces the five PNG report tasks. The PNG scripts
        (visualize_*_dashboard.py) remain in src/ and can still be run by hand.
        """
        run_script("build_dashboard.py")

    @task
    def create_png_reports():
        """Render the printable PNG pages farmers can keep: five reports, trends and locations.

        Runs beside the dashboard. A failed farm or mode is logged and the
        others still render.
        """
        print('CropIntel dashboard delivery only. Standalone PNG rendering disabled.', flush=True)

    @task(retries=0, trigger_rule="all_done")
    def email_reports(run_datetime: str):
        """Optionally email completed farm dashboards without failing monitoring."""
        try:
            run_script("email_reports.py", "--datetime", run_datetime)
        except Exception as error:
            # Delivery errors stay visible in the task log. All report files
            # remain available in the existing outputs/reports directory.
            print(
                f"Optional email step did not complete ({type(error).__name__}). "
                "Reports remain available on Oracle.",
                flush=True,
            )

    @task(retries=0, trigger_rule="all_done")
    def refresh_team_dashboard():
        """Rebuild the team dashboard after email, so this run's delivery status shows.

        Runs even when the email step had problems (trigger_rule all_done),
        because that is exactly when the Error and Not delivered statuses
        matter. Farm dashboards are not rewritten.
        """
        try:
            run_script("build_dashboard.py", "--portfolio-only")
        except Exception as error:
            print(f"Team dashboard refresh did not complete ({type(error).__name__}).", flush=True)

    @task(retries=0, trigger_rule="all_done")
    def email_team_dashboard(run_datetime: str):
        """Email the refreshed team dashboard to the company addresses.

        Recipients come from data/team_recipients.csv. Runs after the team
        dashboard refresh, so the email shows this run's farmer delivery status.
        """
        try:
            run_script("email_reports.py", "--team", "--datetime", run_datetime)
        except Exception as error:
            print(f"Team dashboard email did not complete ({type(error).__name__}).", flush=True)

    @task(retries=0)
    def whatsapp_list(run_datetime: str):
        """Prepare this week's WhatsApp messages for manual sending.

        Writes outputs/whatsapp/CropIntel_WhatsApp_<date>.html with one
        "Send on WhatsApp" button per farmer. Nothing is sent from the server.
        """
        try:
            run_script("whatsapp_list.py", "--datetime", run_datetime)
        except Exception as error:
            print(
                f"Optional WhatsApp list did not complete ({type(error).__name__}). "
                "Dashboards remain available on Oracle.",
                flush=True,
            )

    @task(retries=0, trigger_rule="all_done")
    def cleanup_old_files():
        """Delete files older than one year so the VM disk does not fill up.

        Removes old dashboard archives, landing pages, Sentinel-2 cache scenes
        and Airflow logs (see src/cleanup_outputs.py). Never fails the run.
        """
        try:
            run_script("cleanup_outputs.py")
        except Exception as error:
            print(f"Cleanup did not complete ({type(error).__name__}).", flush=True)

    active_contracts = has_active_contracts()
    inputs_validated = validate_inputs()
    environment_validated = validate_environment()
    report_datetime = capture_run_datetime()

    sentinel2 = extract_s2_regional(report_datetime)
    observed = extract_observed_data(report_datetime)
    forecast = extract_rain_forecast(report_datetime)
    forecast_ecmwf = extract_rain_forecast_ecmwf(report_datetime)
    climate = extract_climate_water(report_datetime)

    raw_outputs_validated = validate_raw_outputs()
    analysis = transform()
    processed_outputs_validated = validate_processed_outputs()

    dashboard = create_dashboard()
    png_reports = create_png_reports()
    email_delivery = email_reports(report_datetime)
    whatsapp_messages = whatsapp_list(report_datetime)
    team_dashboard_status = refresh_team_dashboard()
    team_email = email_team_dashboard(report_datetime)
    cleanup = cleanup_old_files()

    active_contracts >> inputs_validated
    inputs_validated >> environment_validated
    environment_validated >> report_datetime

    # extract_data.py reads s2_current.csv and s2_timeseries.csv in "stac"
    # mode, so Sentinel-2 must finish first. Both receive the same
    # report_datetime, which keeps their 10-day windows identical.
    sentinel2 >> observed

    [observed, forecast, forecast_ecmwf, climate] >> raw_outputs_validated

    raw_outputs_validated >> analysis
    analysis >> processed_outputs_validated

    processed_outputs_validated >> [dashboard, png_reports]

    # Email the dashboards only after they are written. Historical maps are a
    # separate product: cropintel_historical_performance makes them when it is
    # triggered by hand and emails them to the history contacts itself.
    dashboard >> [email_delivery, whatsapp_messages]
    # Email waits for the PNGs too, but runs even if they failed
    # (trigger_rule all_done): the dashboard is still sent.
    png_reports >> email_delivery
    email_delivery >> team_dashboard_status
    team_dashboard_status >> team_email
    [team_email, whatsapp_messages] >> cleanup

cropintel_monitoring()
