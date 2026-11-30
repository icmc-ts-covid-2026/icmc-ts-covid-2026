"""Lazy CLI entry points for the extracted notebook models."""

from functools import partial


def forecast_model(model_id, data, *, population=None, fit_days=30,
                   horizon=30, device=None, seed=2024, epochs=None,
                   target='active_cases'):
    """Use notebook defaults through the common forecast interface."""
    from src.forecast.models.notebook_models import forecast_notebook
    config = {'context_days': fit_days}
    if epochs is not None and model_id.startswith('pytorch_mlp'):
        config['max_epochs'] = epochs
    return forecast_notebook(model_id, data, config, horizon=horizon,
                             target=target, device=device, seed=seed)


forecast_sklearn_mlp = partial(forecast_model, 'sklearn_mlp')
forecast_pytorch_mlp = partial(forecast_model, 'pytorch_mlp')
forecast_pytorch_mlp_sim = partial(forecast_model, 'pytorch_mlp_sim')
forecast_arima = partial(forecast_model, 'arima')
