"""Original notebook PyTorch architecture, loss, and training loop."""

import copy
import torch
from torch import nn
import torch.nn.functional as F


class ForecastMLP(nn.Module):
    """Predict future values, optionally reconstructing the input."""

    def __init__(
        self,
        input_size,
        output_size,
        hidden_sizes=(96, 96, 64, 32, 16),
        dropout=0.1,
    ):
        super().__init__()

        layers = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(previous_size, hidden_size),
                    # nn.LayerNorm(hidden_size),
                    nn.Sigmoid(),
                    nn.Dropout(p=dropout),
                ]
            )
            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


class ReconstructionForecastLoss(nn.Module):
    """Combine reconstruction and forecasting mean squared errors."""

    def __init__(
        self,
        forecast_size,
        reconstruction_weight=1000.0,
        forecast_weight=1.0,
    ):
        super().__init__()
        self.forecast_size = forecast_size
        self.reconstruction_weight = reconstruction_weight
        self.forecast_weight = forecast_weight

    def forward(self, predictions, targets):
        forecast_loss = F.mse_loss(
            predictions[:, -self.forecast_size :],
            targets[:, -self.forecast_size :],
        )

        # Forecast-only model.
        if predictions.shape[1] == self.forecast_size:
            return self.forecast_weight * forecast_loss

        reconstruction_loss = F.mse_loss(
            predictions[:, : -self.forecast_size],
            targets[:, : -self.forecast_size],
        )

        return (
            self.reconstruction_weight * reconstruction_loss
            + self.forecast_weight * forecast_loss
        )


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    max_epochs=500,
    patience=40,
    max_grad_norm=1.0,
    log_every=25,
):
    """Train an initialized model and restore its best validation state."""
    if max_epochs < 1 or patience < 1 or log_every < 1:
        raise ValueError(
            "max_epochs, patience, and log_every must be positive."
        )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became non-finite.")

            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm,
            )
            optimizer.step()

            train_loss_sum += loss.item() * inputs.size(0)
            train_samples += inputs.size(0)

        if train_samples == 0:
            raise ValueError("The training loader produced no samples.")

        train_loss = train_loss_sum / train_samples

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, targets)

                if not torch.isfinite(loss):
                    raise RuntimeError("Validation loss became non-finite.")

                val_loss_sum += loss.item() * inputs.size(0)
                val_samples += inputs.size(0)

        if val_samples == 0:
            raise ValueError("The validation loader produced no samples.")

        val_loss = val_loss_sum / val_samples

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % log_every == 0:
            print(
                f"Epoch {epoch:04d} | "
                f"Training loss: {train_loss:.6f} | "
                f"Validation loss: {val_loss:.6f}"
            )

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    model.eval()

    print(f"Best validation loss: {best_val_loss:.6f}")

    return model, history, best_val_loss


def augment_notebook_windows(
    X_train, y_train, reconstruct_input=True, batch_size=24, curves=3000
):
    """Run the original notebook SIR augmentation cell unchanged."""
    from scipy.integrate import solve_ivp
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset
    import numpy as np

    rng = np.random.default_rng(42)
    number_of_curves = curves
    simulation_days = 730
    population = 1_000_000
    noise_level = 0.03
    days_around_peak = 30

    # aqui a gente pega o H e L (sem atraso)
    input_days = X_train.shape[1]
    forecast_days = y_train.shape[1]

    synthetic_inputs = []
    synthetic_targets = []
    synthetic_scalers = []
    synthetic_info = []

    # esse aqui é o modelo de equações diferenciais acopladas
    # que eu usei na minha ic
    def sir(t, state, beta, gamma):
        susceptible, infected, recovered = state

        new_infections = beta * susceptible * infected
        new_recoveries = gamma * infected

        return [
            -new_infections,
            new_infections - new_recoveries,
            new_recoveries,
        ]

    # isso aqui é o pico de infecção encontrado matematicamente
    def find_peak(t, state, beta, gamma):
        return state[0] - gamma / beta

    find_peak.direction = -1
    find_peak.terminal = False

    for curve_id in range(number_of_curves):
        recovery_days = rng.uniform(6, 18)
        reproduction_number = rng.uniform(1.3, 4.0)

        gamma = 1.0 / recovery_days
        beta = reproduction_number * gamma

        initial_infected = rng.uniform(0.00001, 0.001)
        initial_state = [1.0 - initial_infected, initial_infected, 0.0]

        solution = solve_ivp(
            sir,
            t_span=(0, simulation_days),
            y0=initial_state,
            args=(beta, gamma),
            events=find_peak,
            dense_output=True,
            max_step=2.0,
            rtol=1e-7,
            atol=1e-10,
        )

        if not solution.success or len(solution.t_events[0]) == 0:
            continue

        peak_day = float(solution.t_events[0][0])

        # temos uma solução da equação, ou seja, uma curva
        # também temos o pico
        # agora definimos um intervalo de input/forecast h/l que
        # vamos treinar nosso modelo
        offset = int(
            rng.integers(
                -days_around_peak,
                days_around_peak + 1,
            )
        )

        forecast_start = int(round(peak_day)) + offset
        input_start = forecast_start - input_days
        window_end = forecast_start + forecast_days

        if input_start < 0 or window_end - 1 > simulation_days:
            continue

        days = np.arange(input_start, window_end)
        clean_curve = np.maximum(solution.sol(days)[1], 0) * population

        # agora colocamos uns noise pra ficar + real
        noise = rng.normal(
            loc=0.0,
            scale=noise_level,
            size=len(clean_curve),
        )
        observed_curve = np.maximum(clean_curve * (1.0 + noise), 0)

        observed_input = observed_curve[:input_days]
        observed_future = observed_curve[input_days:]

        # botando um scaler aqui
        ##############
        # lembrar de trocar dependendo do que for utilizado no modelo
        ###########
        scaler = StandardScaler()
        scaler.fit(observed_input.reshape(-1, 1))

        scaled_input = scaler.transform(observed_input.reshape(-1, 1)).ravel()

        scaled_future = scaler.transform(
            observed_future.reshape(-1, 1)
        ).ravel()

        synthetic_inputs.append(scaled_input)
        synthetic_targets.append(scaled_future)
        synthetic_scalers.append(scaler)

        synthetic_info.append(
            {
                "curve_id": curve_id,
                "beta": beta,
                "gamma": gamma,
                "peak_day": peak_day,
                "forecast_start": forecast_start,
                "peak_position_in_window": peak_day - input_start,
            }
        )

    if not synthetic_inputs:
        raise RuntimeError("No valid synthetic windows were generated.")

    X_synthetic = np.asarray(synthetic_inputs, dtype=np.float32)
    y_synthetic = np.asarray(synthetic_targets, dtype=np.float32)

    # Rebuild from the original training arrays to avoid adding duplicates
    # when this cell is executed again.
    X_augmented = np.concatenate([X_train, X_synthetic], axis=0)
    y_augmented = np.concatenate([y_train, y_synthetic], axis=0)

    if reconstruct_input:
        augmented_targets = np.concatenate(
            [X_augmented, y_augmented],
            axis=1,
        )
    else:
        augmented_targets = y_augmented

    train_dataset = TensorDataset(
        torch.from_numpy(X_augmented),
        torch.from_numpy(augmented_targets),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    print("Original training windows:", len(X_train))
    print("Synthetic training windows:", len(X_synthetic))
    print("Augmented inputs:", X_augmented.shape)
    print("Augmented targets:", augmented_targets.shape)
    return train_loader, X_synthetic, y_synthetic
