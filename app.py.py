import os
import json
import sqlite3
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory

# Import local modules
from src.data_generator import generate_synthetic_data
from src.db_setup import setup_database
from src.train import main as train_models, SentimentMLP, preprocess_text
from src.explain import get_xai_explanation
from src.rules import derive_credit_rules
from src.chatbot import process_chat_message

import torch

app = Flask(__name__, template_folder='templates', static_folder='static')

# ---------------------------------------------------------
# Self-healing Startup Check
# ---------------------------------------------------------
def initialize_system():
    print("=== Initializing Credit Risk Intelligence System ===")
    
    data_dir = "data"
    model_dir = "models"
    db_path = "credit_risk.db"
    
    # 1. Ensure directories exist
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # 2. Check and generate CSV data files
    app_csv = os.path.join(data_dir, "application_train.csv")
    bureau_csv = os.path.join(data_dir, "bureau.csv")
    if not os.path.exists(app_csv) or not os.path.exists(bureau_csv):
        print("[INIT] Missing datasets. Running synthetic data generator...")
        generate_synthetic_data(data_dir=data_dir, n_samples=5000)
    else:
        print("[INIT] Datasets verified.")
        
    # 3. Check and build database
    if not os.path.exists(db_path):
        print("[INIT] Database not found. Setting up SQLite database...")
        setup_database(db_path=db_path, data_dir=data_dir)
    else:
        print("[INIT] Database verified.")
        
    # 4. Check and train models
    model_file = os.path.join(model_dir, "best_credit_model.joblib")
    pytorch_file = os.path.join(model_dir, "sentiment_mlp.pth")
    vocab_file = os.path.join(model_dir, "vocab.json")
    
    if not os.path.exists(model_file) or not os.path.exists(pytorch_file) or not os.path.exists(vocab_file):
        print("[INIT] Missing ML models or PyTorch states. Running training pipeline...")
        train_models()
    else:
        print("[INIT] Model artifacts verified.")
        
    print("=== System Initialization Complete! ===\n")

# Run initialization
initialize_system()

# ---------------------------------------------------------
# Static serving & Index Routes
# ---------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/static/<path:path>')
def send_static(path):
    return send_from_directory('static', path)

# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------
@app.route('/api/eda', methods=['GET'])
def get_eda_metrics():
    """Queries the SQLite database to compute statistical summaries and portfolio metrics."""
    conn = sqlite3.connect("credit_risk.db")
    
    # 1. Base statistics
    df_stats = pd.read_sql_query("""
        SELECT COUNT(*) as total_count, AVG(TARGET) as default_rate, 
               AVG(AMT_INCOME_TOTAL) as avg_income, AVG(AMT_CREDIT) as avg_credit 
        FROM application_train;
    """, conn)
    
    stats = {
        'total_count': int(df_stats['total_count'].values[0]),
        'default_rate': float(df_stats['default_rate'].values[0]),
        'avg_income': float(df_stats['avg_income'].values[0]),
        'avg_credit': float(df_stats['avg_credit'].values[0])
    }
    
    # 2. Education level groupings
    df_edu = pd.read_sql_query("""
        SELECT NAME_EDUCATION_TYPE, AVG(TARGET) as rate
        FROM application_train GROUP BY NAME_EDUCATION_TYPE;
    """, conn)
    edu = {
        'labels': df_edu['NAME_EDUCATION_TYPE'].tolist(),
        'rates': [float(x * 100) for x in df_edu['rate'].tolist()]
    }
    
    # 3. Income type groupings
    df_inc = pd.read_sql_query("""
        SELECT NAME_INCOME_TYPE, AVG(TARGET) as rate
        FROM application_train GROUP BY NAME_INCOME_TYPE;
    """, conn)
    income_type = {
        'labels': df_inc['NAME_INCOME_TYPE'].tolist(),
        'rates': [float(x * 100) for x in df_inc['rate'].tolist()]
    }
    
    # 4. External source ratings vs target
    df_ext = pd.read_sql_query("""
        SELECT TARGET, AVG(EXT_SOURCE_1) as ext1, AVG(EXT_SOURCE_2) as ext2, AVG(EXT_SOURCE_3) as ext3
        FROM application_train GROUP BY TARGET;
    """, conn)
    
    ext = {
        'avg_ext1_t0': float(df_ext[df_ext['TARGET'] == 0]['ext1'].values[0]),
        'avg_ext2_t0': float(df_ext[df_ext['TARGET'] == 0]['ext2'].values[0]),
        'avg_ext3_t0': float(df_ext[df_ext['TARGET'] == 0]['ext3'].values[0]),
        'avg_ext1_t1': float(df_ext[df_ext['TARGET'] == 1]['ext1'].values[0]),
        'avg_ext2_t1': float(df_ext[df_ext['TARGET'] == 1]['ext2'].values[0]),
        'avg_ext3_t1': float(df_ext[df_ext['TARGET'] == 1]['ext3'].values[0])
    }
    
    # 5. Debt to Income distribution (histogram bucketization)
    df_dti = pd.read_sql_query("SELECT (AMT_CREDIT / AMT_INCOME_TOTAL) as dti, TARGET FROM application_train;", conn)
    df_dti['dti_bucket'] = pd.cut(df_dti['dti'], bins=[0, 1.5, 2.5, 3.5, 4.5, 5.5, 8.0], 
                                  labels=['0-1.5', '1.5-2.5', '2.5-3.5', '3.5-4.5', '4.5-5.5', '5.5+'])
    dti_grouped = df_dti.groupby('dti_bucket', observed=False).agg(
        rate=('TARGET', 'mean'),
        count=('TARGET', 'count')
    ).reset_index()
    
    dti = {
        'buckets': dti_grouped['dti_bucket'].tolist(),
        'default_densities': [float(x * 100) for x in dti_grouped['rate'].tolist()]
    }
    
    # 6. Fetch 15 sample client IDs to load in the UI
    df_samples = pd.read_sql_query("""
        SELECT * FROM application_train 
        WHERE SK_ID_CURR IN (
            SELECT SK_ID_CURR FROM application_train WHERE TARGET = 1 LIMIT 7
        ) OR SK_ID_CURR IN (
            SELECT SK_ID_CURR FROM application_train WHERE TARGET = 0 LIMIT 8
        ) ORDER BY SK_ID_CURR;
    """, conn)
    sample_clients = df_samples.to_dict(orient="records")
    
    conn.close()
    
    return jsonify({
        'stats': stats,
        'edu': edu,
        'income_type': income_type,
        'ext': ext,
        'dti': dti,
        'sample_clients': sample_clients
    })

@app.route('/api/predict', methods=['POST'])
def predict_risk():
    """Predicts default probability using the trained machine learning classifier."""
    data = request.get_json()
    client_id = request.args.get("client_id")
    
    # Load model
    model = joblib.load("models/best_credit_model.joblib")
    
    # Check if we should load client by ID or read JSON body
    if client_id:
        conn = sqlite3.connect("credit_risk.db")
        try:
            client_df = pd.read_sql_query(f"SELECT * FROM application_train WHERE SK_ID_CURR = {client_id}", conn)
            if len(client_df) == 0:
                return jsonify({"error": f"Client ID {client_id} not found."}), 404
            actual_target = int(client_df['TARGET'].values[0])
            instance_df = client_df.drop(columns=['SK_ID_CURR', 'TARGET'])
        finally:
            conn.close()
    else:
        # Expecting JSON features directly
        required_cols = [
            'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
            'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 
            'AMT_GOODS_PRICE', 'NAME_TYPE_SUITE', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 
            'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'REGION_POPULATION_RELATIVE', 
            'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 
            'OWN_CAR_AGE', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 
            'DAYS_LAST_PHONE_CHANGE'
        ]
        
        # Build 1-row dataframe, filling defaults for fields not supplied
        instance_dict = {}
        for col in required_cols:
            if col in data:
                instance_dict[col] = [data[col]]
            else:
                # Set reasonable defaults
                if col in ['CNT_CHILDREN', 'OWN_CAR_AGE', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 'DAYS_LAST_PHONE_CHANGE']:
                    instance_dict[col] = [0]
                elif col in ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE', 'REGION_POPULATION_RELATIVE', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']:
                    instance_dict[col] = [0.5]
                elif col == 'CODE_GENDER':
                    instance_dict[col] = ['F']
                elif col in ['FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
                    instance_dict[col] = ['N']
                else:
                    instance_dict[col] = ['Unaccompanied']
                    
        instance_df = pd.DataFrame(instance_dict)
        actual_target = None
        
    # Run prediction
    prob = model.predict_proba(instance_df)[0][1]
    
    # Run XAI Explanation
    explanation = get_xai_explanation(model, instance_df)
    
    if actual_target is not None:
        explanation['actual_default'] = actual_target
        
    return jsonify(explanation)

@app.route('/api/sentiment', methods=['POST'])
def check_sentiment():
    """Runs PyTorch MLP to predict qualitative risk band based on note text."""
    data = request.get_json()
    note_text = data.get("note", "")
    
    # Load PyTorch vocab & weights
    vocab_path = "models/vocab.json"
    weights_path = "models/sentiment_mlp.pth"
    
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
        
    vocab_size = len(vocab)
    model = SentimentMLP(vocab_size)
    model.load_state_dict(torch.load(weights_path))
    model.eval()
    
    # Process text
    x_vec = preprocess_text(note_text, vocab)
    x_tensor = torch.tensor(x_vec).unsqueeze(0) # add batch dim
    
    with torch.no_grad():
        outputs = model(x_tensor)
        # Apply Softmax to get probabilities
        probabilities = torch.softmax(outputs, dim=1).numpy()[0]
        
    labels = ["Low", "Medium", "High"]
    predicted_idx = int(torch.argmax(outputs, dim=1).item())
    
    return jsonify({
        'risk_band': labels[predicted_idx],
        'probabilities': {
            'Low': float(probabilities[0]),
            'Medium': float(probabilities[1]),
            'High': float(probabilities[2])
        }
    })

@app.route('/api/rules', methods=['GET'])
def get_derived_rules():
    """Returns derived compliance and audit policy rules from model trees."""
    rules = derive_credit_rules()
    return jsonify(rules)

@app.route('/api/chat', methods=['POST'])
def chatbot_interaction():
    """Conversational endpoint interacting with the SQL agent."""
    data = request.get_json()
    user_message = data.get("message", "")
    
    response = process_chat_message(user_message)
    return jsonify(response)

if __name__ == '__main__':
    # Default port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
