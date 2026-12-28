# TradeX Backend

**A Python FastAPI backend powering TradeX — an AI-assisted quantitative trading and market research platform.**

TradeX Backend provides REST APIs for cryptocurrency market data management, trading strategy generation, machine learning and deep learning result analysis, historical backtesting, Reddit sentiment analysis, and AI-powered trading research.

Built with FastAPI, PostgreSQL, asynchronous SQLAlchemy, and Python, it connects the TradeX frontend with its underlying data processing, strategy evaluation, and AI orchestration services.

## Related Repositories

| Component | Repository |
|---|---|
| Main TradeX Project | [TradeX](https://github.com/MY-Raza/TradeX) |
| Backend API | [TradeX_Backend](https://github.com/MY-Raza/TradeX_Backend) |
| Frontend Application | [TradeX_Frontend](https://github.com/MY-Raza/TradeX_Frontend) |

## Key Features

### 1. Market Data Management
- Fetch and store OHLCV market data from supported exchanges.
- Support for Binance, Bybit, Kraken, and MetaTrader 5.
- Retrieve historical market data from PostgreSQL.
- Query market data using exchange, symbol, and date filters.
- Provide chart-ready OHLCV responses to the frontend.

### 2. Trading Strategy Management
- Retrieve and filter trading strategies.
- Search strategies by symbol and timeframe.
- Access detailed strategy configurations.
- Manage technical indicators and candlestick pattern configurations.
- Support dynamic indicator selection and parameter configuration.

### 3. Strategy Generation
- Generate trading strategies using configurable technical indicators and candlestick patterns.
- Support custom indicator parameters and signal configurations.
- Combine trading signals using the integrated strategy engine.
- Evaluate generated strategies through historical backtesting.
- Persist generated strategy metadata, signals, and performance results.

### 4. Machine Learning & Deep Learning Analytics
- Retrieve stored ML and DL model evaluation results.
- Compare model performance using financial and trading metrics.
- Access metrics including:
  - Net PnL
  - Win rate
  - Profit factor
  - Sharpe ratio
  - Sortino ratio
  - Maximum drawdown
  - Total trades

### 5. Historical Backtesting
- Execute historical trading strategy simulations.
- Configure backtesting parameters and risk settings.
- Generate detailed trade ledgers.
- Persist backtesting runs and their associated metadata.
- Retrieve previous runs and paginated trade records.
- Return performance summaries and chart-ready analytics.

### 6. Reddit Sentiment Analysis
- Collect Reddit posts and comments related to supported cryptocurrencies.
- Analyze sentiment using FinBERT.
- Classify sentiment as positive, neutral, or negative.
- Generate hourly sentiment aggregations.
- Store sentiment results in PostgreSQL.
- Retrieve previously processed sentiment data without rerunning the pipeline.

### 7. AI-Powered Trading Assistant
- Integrate Groq API with an OpenAI-compatible client.
- Use Llama 3.3 70B for natural-language interaction.
- Implement function/tool calling to interact with backend services.
- Retrieve strategies, model results, market data, and sentiment information through AI tools.
- Generate and compare trading strategies.
- Execute backtesting workflows through natural-language instructions.
- Maintain conversation sessions and retrieve chat history.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.11 |
| Backend Framework | FastAPI, Uvicorn |
| API Validation | Pydantic, Pydantic Settings |
| Database | PostgreSQL |
| ORM | SQLAlchemy 2.0 |
| Async Database Driver | asyncpg |
| Data Processing | Pandas, NumPy |
| Technical Analysis | TA-Lib |
| Machine Learning | PyTorch, Hugging Face Transformers |
| NLP & Sentiment | FinBERT, PRAW |
| AI Integration | Groq API, OpenAI SDK |
| Exchange Integration | python-binance, pybit |
| Deployment | Docker, Railway |
| Networking | Tailscale, socat |
| Development Tools | Git, GitHub, Postman |

## Architecture

The backend follows a modular architecture that separates API routing, request validation, database operations, and business logic.

```text
TradeX_Backend/
│
├── app/
│   ├── api/
│   │   └── routes/
│   │       ├── strategies.py
│   │       ├── models.py
│   │       ├── data.py
│   │       ├── backtest.py
│   │       ├── sentiment.py
│   │       ├── createstrategy.py
│   │       └── ai_route.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── db/
│   │   └── session.py
│   │
│   ├── models/
│   │   └── ...
│   │
│   ├── schemas/
│   │   └── ...
│   │
│   ├── services/
│   │   ├── strategy_service.py
│   │   ├── model_service.py
│   │   ├── data_service.py
│   │   ├── backtest_service.py
│   │   ├── sentiment_service.py
│   │   ├── strategy_generator_service.py
│   │   └── ai_service.py
│   │
│   └── main.py
│
├── Dockerfile
├── requirements.txt
├── start.sh
└── README.md
```

### Application Flow

```text
             TradeX Frontend
                    |
                    | HTTP / REST
                    v
              FastAPI Backend
                    |
          +---------+----------+
          |         |          |
          v         v          v
       Routes    Schemas    Services
                              |
                 +------------+------------+
                 |            |            |
                 v            v            v
              Strategy    Backtesting   AI / NLP
                 |            |            |
                 +------------+------------+
                              |
                              v
                       PostgreSQL
                              |
                              v
                  Historical Market Data
                  Strategies & Model Results
                  Backtest & Sentiment Records
```

## API Overview

The backend exposes the following REST API modules.

| Module | Method | Endpoint | Description |
|---|---|---|---|
| Health | GET | `/` | Backend health response |
| Strategies | GET | `/strategies` | List strategies |
| Strategies | GET | `/strategies/filters` | Retrieve filter options |
| Strategies | GET | `/strategies/{strategy_name}` | Retrieve strategy details |
| Models | GET | `/models` | Retrieve ML/DL results |
| Models | GET | `/models/types` | List model types |
| Models | GET | `/models/{model_type}` | Retrieve model results |
| Data | GET | `/data/exchanges` | List exchanges |
| Data | GET | `/data/coins/{exchange}` | List supported coins |
| Data | GET | `/data/last-date` | Retrieve latest stored candle |
| Data | POST | `/data/fetch` | Fetch and store market data |
| Data | GET | `/data/ohlcv` | Retrieve OHLCV data |
| Backtest | GET | `/backtest/strategies` | List backtest strategies |
| Backtest | POST | `/backtest/run` | Execute a backtest |
| Backtest | GET | `/backtest/runs/{strategy_name}` | Retrieve previous runs |
| Backtest | GET | `/backtest/runs/{strategy_name}/{run_id}/ledger` | Retrieve trade ledger |
| Sentiment | GET | `/sentiment/coins` | List supported coins |
| Sentiment | POST | `/sentiment/run` | Execute sentiment analysis |
| Sentiment | GET | `/sentiment/results/{coin}` | Retrieve sentiment results |
| Strategy Generator | POST | `/strategy-generator/create` | Generate a trading strategy |
| Strategy Generator | GET | `/strategy-generator/coins/{exchange}` | Retrieve available coins |
| Strategy Generator | GET | `/strategy-generator/indicators` | Retrieve available indicators |
| Strategy Generator | GET | `/strategy-generator/patterns` | Retrieve candlestick patterns |
| AI | POST | `/ai/chat` | Interact with AI assistant |
| AI | GET | `/ai/history/{session_id}` | Retrieve conversation history |
| AI | DELETE | `/ai/history/{session_id}` | Clear conversation history |

## Getting Started

### Prerequisites

- Python 3.11+
- PostgreSQL
- Git
- Groq API key (for AI assistant functionality)
- Access to the TradeX core project and its required dependencies

### 1. Clone the Repository

```bash
git clone https://github.com/MY-Raza/TradeX_Backend.git

cd TradeX_Backend
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

The requirements file also installs the required TradeX core package from its pinned GitHub revision.

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
DATABASE_URL=postgresql+asyncpg://db_user:db_password@localhost:5432/tradex

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile

APP_ENV=development
DEBUG=false

DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10
DB_POOL_PRE_PING=true

EXTRA_ORIGINS=http://localhost:5173
```

**Configuration notes:**
- `DATABASE_URL`: PostgreSQL connection string.
- `GROQ_API_KEY`: Required for AI assistant functionality.
- `GROQ_MODEL`: Optional model selection.
- `EXTRA_ORIGINS`: Additional frontend origins permitted by CORS.
- Database pool settings control SQLAlchemy connection pooling.

Never commit `.env` files or API credentials to version control.

### 5. Database Configuration

TradeX uses PostgreSQL with SQLAlchemy's asynchronous engine.

The backend expects the database schemas and data structures required by the TradeX core project, including market data, strategy records, model results, backtesting records, and sentiment data.

**Important:** The application does not automatically provision the complete database schema or populate historical market data. Configure the required database structures and data before using the corresponding API modules.

### 6. Run the Backend

Start the development server:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

## API Documentation

FastAPI automatically generates interactive API documentation.

**Swagger UI:**
```text
http://127.0.0.1:8000/docs
```

**ReDoc:**
```text
http://127.0.0.1:8000/redoc
```

## Example API Requests

### Check Backend Status

```bash
curl http://127.0.0.1:8000/
```

### Retrieve Supported Exchanges

```bash
curl http://127.0.0.1:8000/data/exchanges
```

### Retrieve Trading Strategies

```bash
curl http://127.0.0.1:8000/strategies
```

### Interact with the AI Assistant

```bash
curl -X POST http://127.0.0.1:8000/ai/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"List the available BTC strategies for the 1h timeframe.\"}"
```

## Deployment

The backend includes a Dockerfile and startup script for containerized deployment.

The deployment configuration uses Tailscale userspace networking and TCP tunneling to connect the application to PostgreSQL over a private network.

Deployment-specific configuration includes:

- `TAILSCALE_AUTHKEY`
- `PORT`
- `DATABASE_URL`
- `GROQ_API_KEY`

Review the network destination and deployment configuration in `start.sh` before deploying to a different environment.

## Security Considerations

- Store database credentials and API keys in environment variables.
- Never expose secrets in source code or application logs.
- Keep production debug mode disabled.
- Restrict database access to trusted services.
- Configure allowed CORS origins appropriately.
- Use secure network connections for production deployments.

## Project Scope

TradeX Backend is designed for market data processing, quantitative strategy research, AI-assisted analysis, and historical backtesting.

The backtesting and analytics functionality should not be interpreted as a guarantee of future trading performance or profitability.

---

**Developed by [Muhammad Yasir Raza Attari](https://github.com/MY-Raza)**

[GitHub](https://github.com/MY-Raza) | [TradeX Main Repository](https://github.com/MY-Raza/TradeX)
