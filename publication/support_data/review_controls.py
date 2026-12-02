"""Insert the common kinematic rules and sensitivity controls into the supporting-data archive."""
import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("endpoint_and_trend_controls", ROOT / "controls/reproduce.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

DESCRIPTIONS = {
    "edge_endpoint": ("source movie (or equal-movie summary) and method",
                      "Fixed 60-minute endpoint forecasts in native MDCK Edge pixels."),
    "tlili_endpoint": ("target channel and method",
                       "Fixed 60-minute forecasts for 868 matched Tlili origins in native movie pixels."),
    "gaussian_spread": ("candidate standard deviation",
                        "Synthetic Gaussian control. Closest-member MSE and exact population energy score."),
    "functional_trend": ("prespecified temporal covariance model",
                         "Conditional randomization of the common-support functional on 22 source islands."),
}
COLUMNS = {
    "endpoint_rmse_px": ("px", "Fig 1A: equal-movie mean endpoint RMSE. In controls/: Euclidean endpoint RMSE in native movie pixels per recording or channel, and an equal-movie mean for the Edge summary."),
    "candidate_sd": ("standardized units", "Per-axis displacement standard deviation of the synthetic Gaussian forecast."),
    "nearest_mse": ("standardized units squared", "Mean squared Euclidean distance to the closest of 64 synthetic draws."),
    "nearest_mse_mcse": ("standardized units squared", "Monte Carlo standard error from the 20 independent batch means."),
    "population_energy": ("standardized units", "Population energy score under the specified bivariate Gaussian truth."),
    "time_correlation": ("coefficient", "Within-island correlation parameter in the restricted temporal covariance."),
    "shared_covariance_weight": ("fraction", "Shared covariance weight at equal normalized recording progress."),
    "observed_decrease_frequency": ("fraction", "Observed frequency of functional decreases, averaged equally across islands."),
    "reference_draws": ("count", "Number of conditional simulations under the designated covariance."),
    "null_decrease_frequency": ("fraction", "Mean equal-island frequency of decreases across conditional simulations."),
    "conditional_p": ("probability", "Upper-tail Monte Carlo rank probability with an add-one correction."),
}


def add_to_archive(contents, index, encode, records):
    # Fig 5A was just built from the trusted/replayed matched-channel inputs.
    fig = pd.DataFrame(records(contents["figures/Fig5A.csv"])).astype({"origins": int, "rmse": float})
    frames = module.tables(tlili_scores=fig)
    index = [row for row in index if not row["file"].startswith("controls/")]
    for name, frame in frames.items():
        path = f"controls/{name}.csv"
        contents[path] = frame.to_csv(index=False, lineterminator="\n", float_format="%.15g").encode()
        unit, desc = DESCRIPTIONS[name]
        index.append(dict(file=path, rows=len(frame), unit_of_observation=unit, description=desc))
    contents["files.csv"] = encode(index)
    columns = {r["column"]: r for r in records(contents["columns.csv"])}
    for column, (unit, definition) in COLUMNS.items():
        if column in columns and columns[column]["unit"] != unit:
            raise ValueError(f"Conflicting unit for column {column}")
        columns[column] = dict(column=column, unit=unit, definition=definition)
    contents["columns.csv"] = encode([columns[key] for key in sorted(columns)])
    contents["controls/Guide.txt"] = (
        "Endpoint errors are Euclidean RMSE in native pixels. In edge_endpoint the movie summaries "
        "give each movie equal weight after taking its square root. In tlili_endpoint the same 868 "
        "origins contribute to all nine methods and both target channels. hour=previous 60-min "
        "displacement; half_hour=one half of it; last=six times last 10-min displacement; zero=no "
        "motion; proposal=trained base; selected=validation-selected candidate; ridge and point_mlp="
        "continuous linear and neural corrections; mean64=ensemble mean. Dataset pixel scales differ.\n\n"
        "gaussian_spread uses 64 draws against a standard bivariate Gaussian truth, comparing "
        "the closest-member MSE with the population energy score. functional_trend uses conditional "
        "randomization based on quadratic temporal trends in 22 source islands and six covariance models. "
        "Full protocols, underlying inputs and scripts: "
        "https://github.com/dmitriy5143/epithelial-motion-forecasting/blob/v0.4.0/controls/README.md\n"
    ).encode()
