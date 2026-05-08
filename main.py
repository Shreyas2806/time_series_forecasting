"""
CLI entry-point for the Time Series Forecasting Pipeline.

Usage:
  python main.py generate              # Generate synthetic dataset
  python main.py train                 # Train all models on all states
  python main.py evaluate              # Validate + compare models
  python main.py select                # Pick best model per state
  python main.py forecast --state Karnataka   # 8-week forecast for one state
  python main.py forecast_all          # Forecast all states
  python main.py serve                 # Start FastAPI server
"""
import argparse
import sys

from src.utils import setup_logger

logger = setup_logger("main")


# ── Sub-commands ──────────────────────────────────────────────────────────────

def cmd_generate(args):
    from generate_dataset import generate
    generate()


def cmd_train(args):
    from src.data_loader      import DataLoader
    from src.preprocessing    import Preprocessor
    from src.train_arima      import ARIMATrainer
    from src.train_prophet    import ProphetTrainer
    from src.train_xgboost    import XGBoostTrainer
    from src.train_lstm       import LSTMTrainer
    from src.config           import STATES

    logger.info("=== TRAINING PIPELINE START ===")

    data    = DataLoader().load()
    prep    = Preprocessor()
    state_data = prep.process(data)

    # Optionally filter to specific states
    if hasattr(args, "states") and args.states:
        target = [s.strip().title() for s in args.states.split(",")]
        state_data = {k: v for k, v in state_data.items() if k in target}

    trainers = {
        "ARIMA":   ARIMATrainer(),
        "Prophet": ProphetTrainer(),
        "XGBoost": XGBoostTrainer(),
        "LSTM":    LSTMTrainer(),
    }

    for state, series in state_data.items():
        logger.info(f"\n{'-'*50}\nState: {state}  ({len(series)} weekly obs)\n{'-'*50}")
        for name, trainer in trainers.items():
            try:
                info = trainer.train(state, series)
                logger.info(f"  [OK] {name} trained: {info}")
            except Exception as e:
                logger.warning(f"  [FAIL] {name}: {e}")

    logger.info("=== TRAINING PIPELINE COMPLETE ===")
    return state_data


def cmd_evaluate(args):
    from src.data_loader      import DataLoader
    from src.preprocessing    import Preprocessor
    from src.evaluate         import ModelEvaluator
    from src.model_selection  import ModelSelector
    from src.train_arima      import ARIMATrainer
    from src.train_prophet    import ProphetTrainer
    from src.train_xgboost    import XGBoostTrainer
    from src.train_lstm       import LSTMTrainer
    from src.utils            import plot_model_comparison

    logger.info("=== EVALUATION START ===")

    data       = DataLoader().load()
    state_data = Preprocessor().process(data)

    evaluator = ModelEvaluator()
    metrics_df = evaluator.evaluate_all(
        state_data,
        ARIMATrainer(), ProphetTrainer(), XGBoostTrainer(), LSTMTrainer(),
    )

    # Plots
    for state, grp in metrics_df.groupby("state"):
        try:
            plot_model_comparison(grp.reset_index(drop=True), state)
        except Exception:
            pass

    # Select best models
    selector = ModelSelector()
    registry = selector.select(metrics_df)
    logger.info(f"Best model registry: {registry}")
    logger.info("=== EVALUATION COMPLETE ===")
    return metrics_df


def cmd_select(args):
    from src.model_selection import ModelSelector
    registry = ModelSelector().select()
    print("\nBest Models Per State:")
    for state, model in registry.items():
        print(f"  {state:<20} → {model}")


def cmd_forecast(args):
    from src.data_loader   import DataLoader
    from src.preprocessing import Preprocessor
    from src.forecasting   import ForecastingEngine
    from src.utils         import plot_forecast_horizon
    import json

    state = args.state.strip().title()
    logger.info(f"=== FORECAST: {state} ===")

    data       = DataLoader().load()
    state_data = Preprocessor().process(data)

    if state not in state_data:
        logger.error(f"State '{state}' not in dataset. Available: {list(state_data.keys())}")
        sys.exit(1)

    engine = ForecastingEngine()
    result = engine.forecast_state(state, state_data[state])

    print(f"\n{'='*55}")
    print(f"  8-Week Forecast  |  {state}  |  Model: {result['model_used']}")
    print(f"{'='*55}")
    print(f"  {'Date':<14}  {'Forecast':>12}")
    print(f"  {'-'*14}  {'-'*12}")
    for row in result["forecast"]:
        print(f"  {row['date']:<14}  {row['forecast']:>12,.2f}")
    print(f"{'='*55}\n")

    # Save plot
    try:
        import pandas as pd
        fc_df = pd.DataFrame(result["forecast"])
        plot_forecast_horizon(state_data[state], fc_df, state, result["model_used"])
    except Exception as e:
        logger.warning(f"Could not generate plot: {e}")

    return result


def cmd_forecast_all(args):
    from src.data_loader   import DataLoader
    from src.preprocessing import Preprocessor
    from src.forecasting   import ForecastingEngine

    data       = DataLoader().load()
    state_data = Preprocessor().process(data)
    engine     = ForecastingEngine()
    results    = engine.forecast_all(state_data)

    for state, res in results.items():
        if "error" in res:
            print(f"  {state}: ERROR - {res['error']}")
        else:
            first = res["forecast"][0] if res["forecast"] else {}
            print(f"  {state:<20} | {res['model_used']:<10} | "
                  f"First week: {first.get('date','')} -> {first.get('forecast',''):.2f}")
    return results


def cmd_serve(args):
    import uvicorn
    host = getattr(args, "host", "0.0.0.0")
    port = getattr(args, "port", 8000)
    logger.info(f"Starting API server at http://{host}:{port}")
    logger.info(f"Swagger docs → http://{host}:{port}/docs")
    uvicorn.run("src.api:app", host=host, port=port, reload=False)


# ── Argument parser ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Time Series Sales Forecasting Pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("generate",    help="Generate synthetic dataset")

    p_train = sub.add_parser("train", help="Train all models")
    p_train.add_argument("--states", type=str, default=None,
                         help="Comma-separated state names to train (default: all)")

    sub.add_parser("evaluate",    help="Validate models and compare metrics")
    sub.add_parser("select",      help="Select best model per state")

    p_fc = sub.add_parser("forecast", help="Forecast for one state")
    p_fc.add_argument("--state", type=str, required=True, help="State name")

    sub.add_parser("forecast_all", help="Forecast all states")

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    return parser


# ── Entry point ───────────────────────────────────────────────────────────────
COMMANDS = {
    "generate":     cmd_generate,
    "train":        cmd_train,
    "evaluate":     cmd_evaluate,
    "select":       cmd_select,
    "forecast":     cmd_forecast,
    "forecast_all": cmd_forecast_all,
    "serve":        cmd_serve,
}

if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    COMMANDS[args.command](args)
