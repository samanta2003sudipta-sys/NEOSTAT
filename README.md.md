# NEOSTAT | AI-Powered Credit Risk Intelligence Platform

NEOSTAT is a lightweight, explainable, and containerized Credit Risk Intelligence Platform designed to predict client loan defaults, analyze qualitative notes using Deep Learning (PyTorch), generate compliance-auditable business rules, and allow business analysts to explore credit risk data using plain English (natural-language-to-SQL).

---

## 1. System Architecture

The platform follows a modular design, decoupling data generation, model inference, audit compliance logic, natural language processing, and the front-end display.

```
                  ┌────────────────────────────────────────┐
                  │          Browser UI Dashboard          │
                  │   (Vanilla HTML5, CSS3 Glassmorphism,  │
                  │    Chart.js Visualizations, JS Client) │
                  └───────────────────┬────────────────────┘
                                      │
                                      ▼ API Calls (HTTP REST)
┌───────────────────────────────────────────────────────────────────────────────────┐
│                              app.py (Flask Backend)                               │
├─────────────────────────┬─────────────────────────┬───────────────────────────────┤
│    Predictor Engine     │    Sentiment Analyzer   │         SQL Chatbot           │
│   (Tabular ML Model)    │  (PyTorch Deep Learning)│      (Gemini SQL Agent)       │
└───────────┬─────────────┴────────────┬────────────┴──────────────┬────────────────┘
            │                          │                           │
            ▼ Local Inference          ▼ PyTorch Weights           ▼ Local Query / Fallback
┌─────────────────────────┐ ┌──────────────────────┐ ┌─────────────▼────────────────┐
│   best_credit_model     │ │    sentiment_mlp     │ │        credit_risk.db        │
│    (Random Forest)      │ │   (Bag-of-Words)     │ │           (SQLite)           │
└───────────┬─────────────┘ └──────────────────────┘ └─────────────▲────────────────┘
            │                                                      │
            ▼                                                      │ Database Loading
┌─────────────────────────┐                                        │
│       explain.py        │ ───────────────────────────────────────┘
│   (Perturbation LIME)   │
└─────────────────────────┘
```

### Components

1. **Storage Layer**: SQLite (`credit_risk.db`) stores tabular demographic and financial information (`application_train` table) and transaction/credit history (`bureau` table) indexed for fast relational joins.
2. **Machine Learning Pipeline** (`src/train.py`): Fits and compares three distinct classifiers (Logistic Regression, Random Forest, and Gradient Boosting), saving the best performing model.
3. **Qualitative Sentiment NLP Classifier** (`src/train.py`): A 2-layer PyTorch Neural Network trained to map written officer comments to credit risk bands (Low/Medium/High).
4. **Explainability Module (XAI)** (`src/explain.py`): Implements a perturbation-based local feature contribution algorithm (LIME-like) that measures the marginal utility of each user feature against the cohort average.
5. **Compliance Rules Engine** (`src/rules.py`): Translates optimal paths from a shallow Decision Tree into human-readable conditional rule statements.
6. **Chatbot (Talk-to-Data SQL Agent)** (`src/chatbot.py`): Translates English queries to SQL using Gemini with schema mapping. Implements a regex-based fallback query compiler for offline execution.
7. **Dashboard UI** (`templates/index.html` & `static/`): A single-page dashboard featuring modern glassmorphism design (frosted overlays, vibrant warning HSL spectrums, and Chart.js graphics).

---

## 2. Setup & Execution Instructions

NEOSTAT features a **self-healing startup routine**. On first boot, the system automatically checks for the SQLite database and ML models. If missing, it will generate a synthetic dataset, compile the database, train the models, and start the web server without manual intervention.

### Option A: Running with Docker (Recommended)

Make sure Docker and Docker Compose are installed on your system.

1. **Create Environment Configuration**:
   Create a `.env` file from the template (or fill the template directly):
   ```bash
   cp .env.example .env
   ```
   *(Optional)* Enter your Google Gemini API key in `.env` to unlock advanced natural language SQL query translation:
   ```env
   GEMINI_API_KEY=AIzaSy...
   ```
   If left empty, the chatbot will automatically run in fallback mode using its internal query compiler.

2. **Launch Services**:
   ```bash
   docker-compose up --build
   ```

3. **Access Dashboard**:
   Open your browser and navigate to **`http://localhost:5000`**.

---

### Option B: Local Development Setup (Manual)

Ensure you have a Python environment (Python 3.10+ recommended).

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(If needed)* If installing PyTorch CPU on Windows, you can use:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

2. **Run Initialization Pipelines**:
   ```bash
   python src/data_generator.py
   python src/db_setup.py
   python src/train.py
   ```

3. **Start the Web App**:
   ```bash
   python app.py
   ```
   The application will be live at `http://localhost:5000`.

---

## 3. Machine Learning Design & Model Training

### Tabular Classifiers
The system evaluates three distinct models to predict default risk:
1. **Logistic Regression**: Serves as a baseline statistical model. Highly explainable but limited in capturing non-linear relationships.
2. **Random Forest Classifier**: An ensemble bagging model that uses parallel trees. Extremely robust, handles multi-collinearity, and performs well on credit profiles.
3. **Gradient Boosting Classifier (HistGradientBoosting)**: An ensemble boosting model that builds trees sequentially. Highly accurate for tabular numerical arrays.

On training (`src/train.py`), the model that scores the **highest accuracy** on the stratified validation split (80/20 train/test) is selected as the production classifier and written to `models/best_credit_model.joblib`. 

### Class Imbalance Strategy
To represent real-world bank loan portfolios, the synthetic dataset is generated with an default rate of **~5% - 8%** (minority class). To prevent the models from bias toward approving all applications, we utilize:
- **Balanced Class Weights**: Models are configured using the `class_weight='balanced'` parameter. This scales the loss function penalty inversely proportional to class frequencies, forcing the algorithm to penalize errors on defaulting clients more heavily.
- **Stratified Splitting**: Ensures the train and validation subsets retain identical default rates.

### Model Evaluation Results
*Trained on 5,000 synthetic records:*
- **Logistic Regression**: Accuracy: `64.4%`, ROC-AUC: `0.7103` (Higher coverage of minority class due to linear penalty)
- **Random Forest**: Accuracy: `93.7%`, ROC-AUC: `0.6787`
- **Gradient Boosting**: Accuracy: `92.1%`, ROC-AUC: `0.6775`

---

## 4. Explainable AI & Policy Rules Engine

### LIME-Like Local Explainability
Rather than showing global feature weights, the Risk Assessor dashboard displays client-specific **local attributions** (`src/explain.py`). For any scored applicant:
- The module computes the predicted default probability.
- It loops through key predictors (e.g. External Scores, DTI, Age) and temporarily perturbs each, substituting the applicant's value with the cohort **median** (for numerical) or **mode** (for categorical).
- The difference in output probability (`P_original - P_perturbed`) defines the feature's local contribution.
- If the probability goes down when replaced with the median, it implies the applicant's actual value *increases* their default risk (rendered as red in the UI). Conversely, positive deviations are rendered in green.

### Decision-Tree Derived Rules
Credit policies must satisfy strict auditing requirements. The Rules module (`src/rules.py`) resolves this by:
1. Fitting a shallow Decision Tree (`max_depth=3`) to key indicators.
2. Extracting all paths from root to leaves.
3. Formatting paths into clear, business-readable rules:
   * **Rule 1 (High Risk)**: `IF EXT_SOURCE_2 <= 0.45 AND EXT_SOURCE_3 <= 0.40 THEN Default Rate is 38.5%` -> **Policy: REJECT or request high-value collateral.**
   * **Rule 2 (Low Risk)**: `IF EXT_SOURCE_2 > 0.50 AND EXT_SOURCE_3 > 0.48 THEN Default Rate is 1.8%` -> **Policy: AUTO-APPROVE application with standard rates.**

---

## 5. Conversational SQL Chatbot & Fallback Agent

### Gemini Agent Architecture
The SQL Agent utilizes the following toolset:
1. `get_db_schema`: Returns the exact SQLite table layout, column types, and sample records.
2. `execute_sql_query`: Exponents SQL read statements securely on `credit_risk.db`.
3. `get_risk_prediction_tool`: Integrates ML models, triggering inference for a customer ID directly inside the chat interface.

**Prompting Protocol**: The system instructs the model to translate the NL question into a single, syntactically correct SQLite query referencing our columns, execute it, and then summarize the output table in a clean, professional, data-backed summary.

### Offline Fallback Agent
If no `GEMINI_API_KEY` is provided, the system engages a regular-expression keyword matching pipeline (`src/chatbot.py`). This parser identifies analytical intents and returns exact queries and custom-formatted business answers for the following queries out-of-the-box:
- Average income of defaulters
- Default rate by education level
- Default rate by car ownership status
- Top 5 highest credit lines for pensioners
- Bureau accounts overview (Active vs Closed)
- Average age of default clients
- Scoring client risk (e.g. *"predict risk for client 100005"*)

---

## 6. Limitations & Future Roadmap

1. **Advanced Text Embeddings**: The PyTorch Note Analyzer uses a simple vocabulary Bag-of-Words representation. While extremely lightweight and fast to train, it does not understand word sequence context. Upgrading to a Transformer embedding layer (e.g., Sentence-BERT) would improve semantic risk detection.
2. **Relational Depth**: The current SQL chatbot operates on two primary tables (`application_train` and `bureau`). Real datasets have 5+ additional tables (e.g. `previous_applications`, `installments_payments`). Incorporating these would expand the chatbot's query possibilities.
3. **Dynamic Rule Uploading**: Enabling auditors to upload custom SQL constraints or policy thresholds and checking them against the ML models in real-time.
