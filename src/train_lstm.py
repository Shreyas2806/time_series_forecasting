"""LSTM Trainer using TensorFlow/Keras with sliding window sequences."""
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZON, LSTM_CONFIG, SAVED_MODELS_DIR, VALIDATION_WEEKS
from src.utils import setup_logger, save_artifact, load_artifact

logger = setup_logger(__name__)


class LSTMTrainer:
    MODEL_NAME = "LSTM"

    def __init__(self):
        self.models: Dict[str, object] = {}
        self.scalers: Dict[str, object] = {}

    # ── public ────────────────────────────────────────────────────────────────
    def train(self, state: str, series: pd.Series) -> Dict:
        tf = self._import_tf()
        from sklearn.preprocessing import MinMaxScaler

        train, _ = self._split(series)
        logger.info(f"[LSTM] Training {state} on {len(train)} weeks …")

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(train.values.reshape(-1, 1)).flatten()

        look_back = LSTM_CONFIG["look_back"]
        X, y = self._make_sequences(scaled, look_back)

        if len(X) < 5:
            logger.warning(f"[LSTM] {state}: insufficient data for LSTM, skipping.")
            return {"state": state, "model": self.MODEL_NAME, "status": "skipped"}

        X = X.reshape(X.shape[0], X.shape[1], 1)

        model = self._build_model(tf, look_back)
        cb = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=LSTM_CONFIG["patience"],
                restore_best_weights=True
            )
        ]
        model.fit(
            X, y,
            epochs=LSTM_CONFIG["epochs"],
            batch_size=LSTM_CONFIG["batch_size"],
            validation_split=LSTM_CONFIG["validation_split"],
            callbacks=cb,
            verbose=0,
        )

        self.models[state]  = model
        self.scalers[state] = scaler

        model_path  = SAVED_MODELS_DIR / f"lstm_{state.replace(' ', '_')}.keras"
        scaler_path = SAVED_MODELS_DIR / f"lstm_{state.replace(' ', '_')}_scaler.joblib"
        model.save(str(model_path))
        save_artifact(scaler, scaler_path)
        logger.info(f"[LSTM] {state} saved → {model_path}")
        return {"state": state, "model": self.MODEL_NAME, "epochs_trained": LSTM_CONFIG["epochs"]}

    def validate(self, state: str, series: pd.Series) -> Dict:
        model, scaler = self._load(state)
        train, val = self._split(series)
        preds_scaled = self._recursive_forecast(model, scaler, train, len(val))
        preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
        return _metrics(val.values, preds, state, self.MODEL_NAME)

    def forecast(self, state: str, series: pd.Series) -> pd.DataFrame:
        """Refit on full series and return 8-week forecast."""
        tf = self._import_tf()
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(series.values.reshape(-1, 1)).flatten()

        look_back = LSTM_CONFIG["look_back"]
        X, y = self._make_sequences(scaled, look_back)
        if len(X) < 5:
            # Fallback: repeat last value
            preds = np.full(FORECAST_HORIZON, series.iloc[-1])
        else:
            X = X.reshape(X.shape[0], X.shape[1], 1)
            model = self._build_model(tf, look_back)
            cb = [tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=LSTM_CONFIG["patience"],
                restore_best_weights=True)]
            model.fit(X, y, epochs=LSTM_CONFIG["epochs"],
                      batch_size=LSTM_CONFIG["batch_size"],
                      validation_split=LSTM_CONFIG["validation_split"],
                      callbacks=cb, verbose=0)
            preds_scaled = self._recursive_forecast(model, scaler, series, FORECAST_HORIZON)
            preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

        last_date = series.index[-1]
        dates = pd.date_range(start=last_date + pd.DateOffset(weeks=1),
                              periods=FORECAST_HORIZON, freq="W-MON")
        return pd.DataFrame({
            "date":     dates.strftime("%Y-%m-%d"),
            "forecast": np.maximum(preds, 0).round(2),
        })

    # ── private ───────────────────────────────────────────────────────────────
    def _split(self, series):
        return series.iloc[:-VALIDATION_WEEKS], series.iloc[-VALIDATION_WEEKS:]

    def _make_sequences(self, scaled: np.ndarray, look_back: int) -> Tuple:
        X, y = [], []
        for i in range(look_back, len(scaled)):
            X.append(scaled[i - look_back:i])
            y.append(scaled[i])
        return np.array(X), np.array(y)

    def _build_model(self, tf, look_back: int):
        model = tf.keras.Sequential([
            tf.keras.layers.LSTM(LSTM_CONFIG["units_1"], return_sequences=True,
                                  input_shape=(look_back, 1)),
            tf.keras.layers.Dropout(LSTM_CONFIG["dropout"]),
            tf.keras.layers.LSTM(LSTM_CONFIG["units_2"], return_sequences=False),
            tf.keras.layers.Dropout(LSTM_CONFIG["dropout"]),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        return model

    def _recursive_forecast(self, model, scaler, history: pd.Series,
                             n_steps: int) -> np.ndarray:
        look_back = LSTM_CONFIG["look_back"]
        scaled = scaler.transform(history.values.reshape(-1, 1)).flatten()
        window = list(scaled[-look_back:])
        preds = []
        for _ in range(n_steps):
            x = np.array(window[-look_back:]).reshape(1, look_back, 1)
            p = float(model.predict(x, verbose=0)[0][0])
            preds.append(p)
            window.append(p)
        return np.array(preds)

    def _load(self, state: str):
        if state in self.models:
            return self.models[state], self.scalers[state]
        tf = self._import_tf()
        model_path  = SAVED_MODELS_DIR / f"lstm_{state.replace(' ', '_')}.keras"
        scaler_path = SAVED_MODELS_DIR / f"lstm_{state.replace(' ', '_')}_scaler.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"No LSTM model for {state}.")
        model  = tf.keras.models.load_model(str(model_path))
        scaler = load_artifact(scaler_path)
        self.models[state]  = model
        self.scalers[state] = scaler
        return model, scaler

    @staticmethod
    def _import_tf():
        try:
            import tensorflow as tf
            tf.get_logger().setLevel("ERROR")
            return tf
        except ImportError:
            raise ImportError("TensorFlow not installed. Run: pip install tensorflow")


def _metrics(actual, predicted, state, model):
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100) if mask.any() else 0.0
    return {"state": state, "model": model, "MAE": round(mae, 4),
            "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
