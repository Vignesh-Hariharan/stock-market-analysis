import numpy as np
import pandas as pd
import sqlite3
import os
import logging
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(db_path, ticker):
    """Load data from SQLite database"""
    try:
        with sqlite3.connect(db_path) as conn:
            query = "SELECT * FROM stock_data WHERE Ticker=?"
            df = pd.read_sql_query(query, conn, params=(ticker,))
        logger.info(f"Successfully loaded {len(df)} rows of data")
        # Convert 'Date' column to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except Exception as e:
        logger.error(f"Error loading data from {db_path}: {e}")
        raise

def prepare_data(df, sequence_length=60, val_frac=0.15, test_frac=0.15):
    """Split by date into train / validation / test, then build LSTM windows.

    The scalers are fit on the training rows only, so their min/max never see
    later prices. Each window uses only the days before its target day.
    """
    df = df.sort_values('Date').reset_index(drop=True)
    features = df[['Open', 'High', 'Low', 'Close', 'Volume']].values
    target = df['Close'].values.reshape(-1, 1)

    n = len(df)
    val_start = int(n * (1 - val_frac - test_frac))
    test_start = int(n * (1 - test_frac))

    feature_scaler = MinMaxScaler(feature_range=(0, 1)).fit(features[:val_start])
    target_scaler = MinMaxScaler(feature_range=(0, 1)).fit(target[:val_start])
    scaled_features = feature_scaler.transform(features)
    scaled_target = target_scaler.transform(target)

    splits = {'train': ([], [], []), 'val': ([], [], []), 'test': ([], [], [])}
    for i in range(sequence_length, n):
        name = 'train' if i < val_start else 'val' if i < test_start else 'test'
        X, y, prev_close = splits[name]
        X.append(scaled_features[i - sequence_length:i])
        y.append(scaled_target[i])
        prev_close.append(target[i - 1, 0])

    data = {name: tuple(np.array(part) for part in parts) for name, parts in splits.items()}
    return data, feature_scaler, target_scaler

def build_model(input_shape):
    """Build and compile LSTM model"""
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    return model

def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    """Train the LSTM model, stopping on the validation period (never the test period)"""
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model_checkpoint = ModelCheckpoint('best_model.keras', save_best_only=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-5)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping, model_checkpoint, reduce_lr],
        verbose=1
    )
    return history, model

def evaluate_model(model, X_test, y_test, prev_close, target_scaler):
    """Evaluate on the test period next to a naive baseline (tomorrow = today)"""
    y_pred = model.predict(X_test)
    y_test_inv = target_scaler.inverse_transform(y_test.reshape(-1, 1))
    y_pred_inv = target_scaler.inverse_transform(y_pred)
    naive = prev_close.reshape(-1, 1)

    for name, pred in (("LSTM", y_pred_inv), ("Naive (previous close)", naive)):
        rmse = np.sqrt(mean_squared_error(y_test_inv, pred))
        mae = mean_absolute_error(y_test_inv, pred)
        r2 = r2_score(y_test_inv, pred)
        logger.info(f"{name:<24} RMSE {rmse:8.3f}  MAE {mae:8.3f}  R2 {r2:.4f}")

    return y_test_inv, y_pred_inv

def plot_results(y_test, y_pred, title):
    """Plot actual vs predicted values"""
    plt.figure(figsize=(12, 6))
    plt.plot(y_test, label='Actual')
    plt.plot(y_pred, label='Predicted')
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Stock Price')
    plt.legend()
    plt.savefig(f"{title.replace(' ', '_').lower()}.png")
    logger.info(f"Plot saved as {title.replace(' ', '_').lower()}.png")

def predict_future(model, last_sequence, target_scaler, steps=30):
    """Predict future stock prices based on the last available sequence"""
    future_predictions = []
    
    if last_sequence.size == 0:
        logger.error("Error: No data available for future predictions.")
        return future_predictions

    try:
        current_sequence = last_sequence.reshape((1, last_sequence.shape[0], last_sequence.shape[1]))
    except IndexError as e:
        logger.error(f"IndexError: {e}. The last sequence has incorrect dimensions: {last_sequence.shape}")
        return future_predictions

    # Feature order: Open=0, High=1, Low=2, Close=3, Volume=4
    close_idx = 3
    for _ in range(steps):
        prediction = model.predict(current_sequence)
        future_predictions.append(prediction[0])
        current_sequence = np.roll(current_sequence, -1, axis=1)
        current_sequence[0, -1, close_idx] = prediction[0, 0]

    future_predictions = np.array(future_predictions)
    future_predictions = target_scaler.inverse_transform(future_predictions)
    return future_predictions.flatten()

def main():
    # Arguments
    import argparse
    parser = argparse.ArgumentParser(description="Train LSTM model for stock price prediction")
    parser.add_argument('--db_path', type=str, required=True, help="Path to SQLite database")
    parser.add_argument('--ticker', type=str, default="AAPL", help="Ticker symbol for stock data")
    parser.add_argument('--epochs', type=int, default=50, help="Number of epochs for training")
    parser.add_argument('--batch_size', type=int, default=32, help="Batch size for training")
    args = parser.parse_args()

    # Load data
    df = load_data(args.db_path, args.ticker)

    # Prepare data
    data, feature_scaler, target_scaler = prepare_data(df)
    X_train, y_train, _ = data['train']
    X_val, y_val, _ = data['val']
    X_test, y_test, prev_close = data['test']

    # Build and train model
    model = build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    history, trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=args.epochs, batch_size=args.batch_size)

    # Evaluate model
    y_test_inv, y_pred_inv = evaluate_model(trained_model, X_test, y_test, prev_close, target_scaler)
    plot_results(y_test_inv, y_pred_inv, f"Stock Price Prediction for {args.ticker}")

    # Predict future stock prices
    if X_test.size > 0:
        last_sequence = X_test[-1]
        future_pred = predict_future(trained_model, last_sequence, target_scaler)

        # Plot future predictions
        last_date = df['Date'].iloc[-1]
        future_dates = [last_date + timedelta(days=i) for i in range(1, len(future_pred)+1)]
        plt.figure(figsize=(12, 6))
        plt.plot(df['Date'][-100:], df['Close'][-100:], label='Historical Data')
        plt.plot(future_dates, future_pred, label='Future Prediction')
        plt.title(f"Future Stock Price Prediction for {args.ticker}")
        plt.xlabel('Date')
        plt.ylabel('Stock Price')
        plt.legend()
        plt.savefig(f"future_prediction_{args.ticker}.png")
        logger.info(f"Future prediction plot saved as future_prediction_{args.ticker}.png")

if __name__ == "__main__":
    main()