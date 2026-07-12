# config.py
DATE_COL = "Date"
TEXT_SENT_COL = "Isi_sentimen" 
PRICE_COL  = "Close"
TARGET_COL = "Return"
PRICE_FEATURES = ["High", "Low", "Open", "Volume"]
SENT_FEATURES  = ["Positif", "Negatif", "Netral"]
TICKER_COL = "Ticker"

# forecasting
N_STEPS = 60            # panjang input window (Â±3 bulan bursa)
H_1M    = 1            # horizon 1 hari
H_3M    = 66            # horizon 3 bulan

# research protocol dates
DATA_START = "2015-03-02"
DATA_END = "2025-02-28"
FIRST_DECISION_DATE = "2025-03-03"

# common chronological split boundaries
TRAIN_END = "2022-12-31"
VAL_END = "2024-06-30"
TEST_END = "2025-02-28"

# purge/embargo between splits to reduce target overlap risk
EMBARGO_DAYS = 22

# split ratio fallback for short/new listings
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1


# technical indicators
MA_PERIODS  = [5, 10, 20, 30, 50]
EMA_PERIODS = [5, 12, 26, 30, 50]
RSI_PERIODS = [7, 14, 21]
MACD_CONFIGS = [(12, 26), (5, 20), (10, 30)]



