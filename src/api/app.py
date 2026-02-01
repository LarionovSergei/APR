"""
FastAPI application for credit default prediction
REST API для предсказания дефолта клиента
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Optional
import sys
import os
import time
from prometheus_client import Counter, Histogram, make_asgi_app

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.build_features import CreditFeatureEngineer


# Настройка логирования
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))
logger = logging.getLogger(__name__)


# Создание FastAPI приложения
app = FastAPI(
    title="Credit Default Prediction API",
    description="API для предсказания вероятности дефолта клиента кредитной карты",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Prometheus metrics
REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status_code"]
)
REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "API request latency in seconds",
    ["method", "endpoint"]
)
PREDICTION_COUNT = Counter(
    "api_predictions_total",
    "Total number of predictions by risk level",
    ["risk_level"]
)


@app.middleware("http")
async def metrics_middleware(request, call_next):
    start_time = time.perf_counter()
    response = None
    try:
        response = await call_next(request)
        return response
    finally:
        if request.url.path != "/metrics":
            status_code = response.status_code if response else 500
            REQUEST_COUNT.labels(
                method=request.method,
                endpoint=request.url.path,
                status_code=str(status_code)
            ).inc()
            REQUEST_LATENCY.labels(
                method=request.method,
                endpoint=request.url.path
            ).observe(time.perf_counter() - start_time)


metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# Глобальные переменные для модели
MODEL = None
FEATURE_ENGINEER = None
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/logistic_regression_model.pkl"))
APP_SECRET_KEY = os.getenv("APP_SECRET_KEY")


# Pydantic модель для входных данных
class ClientData(BaseModel):
    """Схема данных клиента"""
    
    LIMIT_BAL: float = Field(..., description="Кредитный лимит", ge=0)
    SEX: int = Field(..., description="Пол (1=мужской, 2=женский)", ge=1, le=2)
    EDUCATION: int = Field(..., description="Образование (1=graduate school, 2=university, 3=high school, 4=others)", ge=1, le=4)
    MARRIAGE: int = Field(..., description="Семейное положение (1=married, 2=single, 3=others)", ge=1, le=3)
    AGE: int = Field(..., description="Возраст", ge=18, le=100)
    
    # История платежей
    PAY_0: int = Field(..., description="Статус платежа в сентябре")
    PAY_2: int = Field(..., description="Статус платежа в августе")
    PAY_3: int = Field(..., description="Статус платежа в июле")
    PAY_4: int = Field(..., description="Статус платежа в июне")
    PAY_5: int = Field(..., description="Статус платежа в мае")
    PAY_6: int = Field(..., description="Статус платежа в апреле")
    
    # Суммы счетов
    BILL_AMT1: float = Field(..., description="Сумма счета в сентябре")
    BILL_AMT2: float = Field(..., description="Сумма счета в августе")
    BILL_AMT3: float = Field(..., description="Сумма счета в июле")
    BILL_AMT4: float = Field(..., description="Сумма счета в июне")
    BILL_AMT5: float = Field(..., description="Сумма счета в мае")
    BILL_AMT6: float = Field(..., description="Сумма счета в апреле")
    
    # Суммы платежей
    PAY_AMT1: float = Field(..., description="Сумма платежа в сентябре", ge=0)
    PAY_AMT2: float = Field(..., description="Сумма платежа в августе", ge=0)
    PAY_AMT3: float = Field(..., description="Сумма платежа в июле", ge=0)
    PAY_AMT4: float = Field(..., description="Сумма платежа в июне", ge=0)
    PAY_AMT5: float = Field(..., description="Сумма платежа в мае", ge=0)
    PAY_AMT6: float = Field(..., description="Сумма платежа в апреле", ge=0)
    
    class Config:
        json_schema_extra = {
            "example": {
                "LIMIT_BAL": 20000,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 1,
                "AGE": 24,
                "PAY_0": 2,
                "PAY_2": 2,
                "PAY_3": -1,
                "PAY_4": -1,
                "PAY_5": -2,
                "PAY_6": -2,
                "BILL_AMT1": 3913,
                "BILL_AMT2": 3102,
                "BILL_AMT3": 689,
                "BILL_AMT4": 0,
                "BILL_AMT5": 0,
                "BILL_AMT6": 0,
                "PAY_AMT1": 0,
                "PAY_AMT2": 689,
                "PAY_AMT3": 0,
                "PAY_AMT4": 0,
                "PAY_AMT5": 0,
                "PAY_AMT6": 0
            }
        }


# Модель ответа
class PredictionResponse(BaseModel):
    """Схема ответа с предсказанием"""
    
    default_prediction: int = Field(..., description="Предсказание (0=не дефолт, 1=дефолт)")
    default_probability: float = Field(..., description="Вероятность дефолта")
    risk_level: str = Field(..., description="Уровень риска")
    
    class Config:
        json_schema_extra = {
            "example": {
                "default_prediction": 1,
                "default_probability": 0.7234,
                "risk_level": "HIGH"
            }
        }


def load_model():
    """Загрузка модели при запуске приложения"""
    global MODEL, FEATURE_ENGINEER
    
    try:
        if not MODEL_PATH.exists():
            logger.warning(f"Model not found at {MODEL_PATH}")
            MODEL = None
            FEATURE_ENGINEER = None
            return False
        
        logger.info(f"Loading model from {MODEL_PATH}")
        MODEL = joblib.load(MODEL_PATH)
        FEATURE_ENGINEER = CreditFeatureEngineer()
        logger.info("Model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        MODEL = None
        FEATURE_ENGINEER = None
        return False


@app.on_event("startup")
async def startup_event():
    """Событие при запуске приложения"""
    logger.info("Starting Credit Default Prediction API...")
    load_model()
    logger.info("API is ready!")


@app.get("/")
async def root():
    """Корневой endpoint"""
    return {
        "message": "Credit Default Prediction API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": MODEL is not None,
        "secret_configured": bool(APP_SECRET_KEY)
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "secret_configured": bool(APP_SECRET_KEY)
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(data: ClientData):
    """
    Предсказание вероятности дефолта
    
    Args:
        data: Данные клиента
        
    Returns:
        PredictionResponse: Предсказание и вероятность
    """
    try:
        # Проверка загрузки модели
        if MODEL is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Please ensure model file exists at models/logistic_regression_model.pkl"
            )
        
        # Преобразование данных в DataFrame
        input_data = pd.DataFrame([data.dict()])
        logger.info(f"Received prediction request for client: {input_data.to_dict('records')}")
        
        # Feature engineering
        if FEATURE_ENGINEER is not None:
            input_data_fe = FEATURE_ENGINEER.transform(input_data)
        else:
            input_data_fe = input_data
        
        # Предсказание
        prediction = MODEL.predict(input_data_fe)[0]
        probability = MODEL.predict_proba(input_data_fe)[0][1]
        
        # Определение уровня риска
        if probability < 0.3:
            risk_level = "LOW"
        elif probability < 0.6:
            risk_level = "MEDIUM"
        else:
            risk_level = "HIGH"

        PREDICTION_COUNT.labels(risk_level=risk_level).inc()
        
        logger.info(f"Prediction: {prediction}, Probability: {probability:.4f}, Risk: {risk_level}")
        
        return PredictionResponse(
            default_prediction=int(prediction),
            default_probability=float(probability),
            risk_level=risk_level
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict_batch")
async def predict_batch(data: list[ClientData]):
    """
    Batch prediction для нескольких клиентов
    
    Args:
        data: Список данных клиентов
        
    Returns:
        list: Список предсказаний
    """
    try:
        if MODEL is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded"
            )
        
        # Преобразование данных
        input_data = pd.DataFrame([d.dict() for d in data])
        
        # Feature engineering
        if FEATURE_ENGINEER is not None:
            input_data_fe = FEATURE_ENGINEER.transform(input_data)
        else:
            input_data_fe = input_data
        
        # Предсказания
        predictions = MODEL.predict(input_data_fe)
        probabilities = MODEL.predict_proba(input_data_fe)[:, 1]
        
        # Формирование ответа
        results = []
        for pred, prob in zip(predictions, probabilities):
            if prob < 0.3:
                risk_level = "LOW"
            elif prob < 0.6:
                risk_level = "MEDIUM"
            else:
                risk_level = "HIGH"

            PREDICTION_COUNT.labels(risk_level=risk_level).inc()
            
            results.append({
                "default_prediction": int(pred),
                "default_probability": float(prob),
                "risk_level": risk_level
            })
        
        logger.info(f"Batch prediction completed for {len(data)} clients")
        return results
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during batch prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/model_info")
async def model_info():
    """Информация о модели"""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        info = {
            "model_type": type(MODEL).__name__,
            "model_loaded": True,
            "model_path": str(MODEL_PATH)
        }
        
        # Дополнительная информация если доступна
        if hasattr(MODEL, 'n_features_in_'):
            info['n_features'] = MODEL.n_features_in_
        
        return info
        
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
