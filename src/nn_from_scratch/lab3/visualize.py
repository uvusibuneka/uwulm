import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize the Steel Industry Energy Consumption dataset over time."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/Steel_industry_data.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab3_steel"))
    parser.add_argument(
        "--resample",
        choices=("15min", "h", "d"),
        default="h",
        help="Resolution for the main interactive time-series plot.",
    )
    return parser.parse_args()


def load_steel_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Steel dataset was not found: {path}")

    data = pd.read_csv(path)
    required = {"date", "Usage_kWh", "CO2(tCO2)", "Load_Type", "WeekStatus", "Day_of_week"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], dayfirst=True, errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date").set_index("date")
    return data


def summarize(data: pd.DataFrame) -> dict:
    usage = data["Usage_kWh"]
    return {
        "rows": len(data),
        "start": data.index.min().isoformat(),
        "end": data.index.max().isoformat(),
        "usage_total_kwh": float(usage.sum()),
        "usage_mean_kwh": float(usage.mean()),
        "usage_peak_kwh": float(usage.max()),
        "usage_peak_at": usage.idxmax().isoformat(),
        "co2_total_tco2": float(data["CO2(tCO2)"].sum()),
        "load_type_counts": data["Load_Type"].value_counts().to_dict(),
        "week_status_counts": data["WeekStatus"].value_counts().to_dict(),
    }


def build_aggregates(data: pd.DataFrame):
    numeric = data.select_dtypes("number")
    hourly = numeric.resample("h").mean()
    daily = numeric.resample("d").agg(
        {
            "Usage_kWh": ["sum", "mean", "max"],
            "CO2(tCO2)": ["sum", "mean"],
            "Lagging_Current_Reactive.Power_kVarh": "mean",
            "Leading_Current_Reactive_Power_kVarh": "mean",
            "Lagging_Current_Power_Factor": "mean",
            "Leading_Current_Power_Factor": "mean",
        }
    )
    daily.columns = ["_".join(column).strip("_") for column in daily.columns]
    monthly = numeric.resample("ME").agg({"Usage_kWh": "sum", "CO2(tCO2)": "sum"})
    return hourly, daily, monthly


def save_interactive_plot(data: pd.DataFrame, daily: pd.DataFrame, args, output_path: Path):
    if args.resample == "15min":
        series = data[["Usage_kWh", "CO2(tCO2)"]]
    else:
        series = data[["Usage_kWh", "CO2(tCO2)"]].resample(args.resample).mean()

    load_daily = (
        data.reset_index()
        .groupby([pd.Grouper(key="date", freq="d"), "Load_Type"])
        .size()
        .unstack(fill_value=0)
    )

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.08,
        subplot_titles=(
            f"Usage_kWh over time ({args.resample})",
            "Daily total Usage_kWh",
            "CO2(tCO2) over time",
            "Daily load-type samples",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series["Usage_kWh"],
            mode="lines",
            name="Usage_kWh",
            line={"color": "#1f77b4", "width": 1.4},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["Usage_kWh_sum"],
            mode="lines",
            name="Daily Usage_kWh sum",
            line={"color": "#2ca02c", "width": 1.8},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series["CO2(tCO2)"],
            mode="lines",
            name="CO2(tCO2)",
            line={"color": "#d62728", "width": 1.3},
        ),
        row=3,
        col=1,
    )
    for column in load_daily.columns:
        fig.add_trace(
            go.Bar(x=load_daily.index, y=load_daily[column], name=str(column)),
            row=4,
            col=1,
        )

    fig.update_layout(
        title="Lab 3 Steel Industry Energy Consumption: Time Visualization",
        height=1100,
        barmode="stack",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
        margin={"l": 70, "r": 30, "t": 95, "b": 45},
    )
    fig.update_yaxes(title_text="kWh", row=1, col=1)
    fig.update_yaxes(title_text="kWh/day", row=2, col=1)
    fig.update_yaxes(title_text="tCO2", row=3, col=1)
    fig.update_yaxes(title_text="samples/day", row=4, col=1)
    fig.write_html(output_path)


def save_static_overview(daily: pd.DataFrame, monthly: pd.DataFrame, output_path: Path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    axes[0].plot(daily.index, daily["Usage_kWh_sum"], color="#1f77b4", linewidth=1.3)
    axes[0].set_title("Daily energy consumption")
    axes[0].set_ylabel("kWh/day")
    axes[0].grid(alpha=0.25)

    axes[1].plot(daily.index, daily["Usage_kWh_max"], color="#ff7f0e", linewidth=1.3)
    axes[1].set_title("Daily peak quarter-hour usage")
    axes[1].set_ylabel("kWh")
    axes[1].grid(alpha=0.25)

    axes[2].bar(monthly.index.strftime("%Y-%m"), monthly["Usage_kWh"], color="#2ca02c")
    axes[2].set_title("Monthly energy consumption")
    axes[2].set_ylabel("kWh/month")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].grid(axis="y", alpha=0.25)

    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_steel_data(args.data)
    hourly, daily, monthly = build_aggregates(data)

    hourly.to_csv(args.output_dir / "steel_hourly_mean.csv")
    daily.to_csv(args.output_dir / "steel_daily_summary.csv")
    monthly.to_csv(args.output_dir / "steel_monthly_summary.csv")

    summary = summarize(data)
    with open(args.output_dir / "steel_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    save_interactive_plot(
        data=data,
        daily=daily,
        args=args,
        output_path=args.output_dir / "steel_time_series.html",
    )
    save_static_overview(daily, monthly, args.output_dir / "steel_time_overview.png")

    print(f"Rows: {summary['rows']}")
    print(f"Time range: {summary['start']} -> {summary['end']}")
    print(f"Total Usage_kWh: {summary['usage_total_kwh']:.2f}")
    print(f"Peak Usage_kWh: {summary['usage_peak_kwh']:.2f} at {summary['usage_peak_at']}")
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
