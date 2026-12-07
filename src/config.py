from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
BANKING_DATA_CSV = DATA_DIR / "banking_data.csv"

POLICIES_DIR = BASE_DIR / "policies"

MODELS_DIR = BASE_DIR / "models"
FRAUD_MODEL_FILE = MODELS_DIR / "fraud_model.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
LOCATION_ENCODER_FILE = MODELS_DIR / "location_encoder.pkl"
POLICY_EMBEDDINGS_FILE = MODELS_DIR / "policy_embeddings.npy"
POLICY_INDEX_FILE = MODELS_DIR / "policy_index.bin"
POLICY_CHUNKS_FILE = MODELS_DIR / "policy_chunks.pkl"
TICKET_INDEX_FILE = MODELS_DIR / "ticket_index.bin"
TICKET_RECORDS_FILE = MODELS_DIR / "ticket_records.pkl"

DB_DIR = BASE_DIR / "db"
DB_PATH = DB_DIR / "banking.db"
SCHEMA_PATH = DB_DIR / "schema.sql"

REPORTS_DIR = BASE_DIR / "reports"

# sentence-transformers model - small, free, runs locally, no API key
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.30

FRAUD_FEATURES = [
    "amount", "hour", "location_enc", "txn_type_enc",
    "is_night", "high_amount", "is_international",
    "customer_fraud_history_rate",
]

DOMESTIC_CITIES = {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad"}
