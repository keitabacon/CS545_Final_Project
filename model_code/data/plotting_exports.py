from pathlib import Path

import numpy as np
import pandas as pd


def save_plotting_data(data_dir, solver, time, truth, prediction, normalize, sd, slope):
    """Export held-out forecasts and the learned Lorenz field in original units."""
    data_dir = Path(data_dir)
    np.savez(
        data_dir / f"lorenz_forecast_{solver}.npz",
        time=time,
        truth=truth,
        prediction=prediction,
    )

    # Match the vector-field notebook's grid on the z=25 slice.
    x, y = np.meshgrid(np.linspace(-22, 22, 17), np.linspace(-28, 28, 17))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 25.0)))
    # Undo scaling for derivatives. The normalization offset has zero derivative.
    derivatives = slope(normalize(points)) * sd
    pd.DataFrame(
        np.column_stack((points, derivatives)),
        columns=["x", "y", "z", "dx", "dy", "dz"],
    ).to_csv(data_dir / f"lorenz_vector_{solver}.csv", index=False)
