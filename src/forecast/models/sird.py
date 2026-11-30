import time

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import nnls


def sird_derivatives(_time, state, population, beta, gamma_r, gamma_d):
    """Calculate the daily flows between the four SIRD compartments."""
    susceptible, infected, _, _ = state
    infections = beta * susceptible * infected / population
    recoveries = gamma_r * infected
    deaths = gamma_d * infected
    return -infections, infections - recoveries - deaths, recoveries, deaths


def fit_sird(window, population):
    """Fit nonnegative SIRD rates using the original centered differences."""
    states = window.to_numpy(dtype=float)
    susceptible, infected = states[1:-1, :2].T
    transmission = 2 * susceptible * infected / population
    removal = 2 * infected
    zero = np.zeros_like(removal)

    # Each block represents a two-day change in S, I, R, or D.
    design = np.vstack([
        np.column_stack((-transmission, zero, zero)),
        np.column_stack((transmission, -removal, -removal)),
        np.column_stack((zero, removal, zero)),
        np.column_stack((zero, zero, removal)),
    ])
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("Too few active cases in the SIRD fitting window.")
    changes = (states[2:] - states[:-2]).T.ravel()
    rates, _ = nnls(design, changes)
    return rates


def forecast_sird(daily, *, population, fit_days, horizon,
                  include_timing=False):
    """Return observed fit data, future compartments, and the fitted rates."""
    if population < 1 or fit_days < 3 or horizon < 1:
        raise ValueError("Use positive population and horizon and >= 3 fit days.")
    if len(daily) < fit_days:
        raise ValueError(f"Need {fit_days} observed days. Found {len(daily)}.")

    daily = daily.tail(fit_days)
    window = pd.DataFrame({
        "susceptible": population - daily["total_cases"],
        "infected": daily["active_cases"],
        "recovered": daily["total_recovered"],
        "deceased": daily["total_deaths"],
    })
    if (window < 0).any().any():
        raise ValueError("Negative SIRD count. Check population and case data.")

    fit_started = time.perf_counter()
    rates = fit_sird(window, population)
    fit_seconds = time.perf_counter() - fit_started
    inference_started = time.perf_counter()
    result = solve_ivp(
        sird_derivatives, (0, horizon), window.iloc[-1].to_numpy(),
        args=(population, *rates), t_eval=np.arange(1, horizon + 1),
        method="LSODA", rtol=1e-8, atol=1e-8,
    )
    if not result.success or not np.isfinite(result.y).all():
        raise ValueError(f"SIRD integration failed: {result.message}")
    inference_seconds = time.perf_counter() - inference_started

    dates = pd.date_range(window.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name="date")
    forecast = pd.DataFrame(result.y.T, index=dates, columns=window.columns)
    parameters = dict(zip(("beta", "gamma_r", "gamma_d"), map(float, rates)))
    if include_timing:
        parameters.update(fit_seconds=fit_seconds,
                          inference_seconds=inference_seconds)
    return window, forecast, parameters
