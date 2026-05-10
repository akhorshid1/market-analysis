import pandas as pd
import torch
import json
from dataloader import SlidingWindowDataset
from datafetcher import DataFetcher
from transformers import iTransformerModel
from constants import FEATURES, CATEGORICAL_FEATURES
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn

# Create FastAPI app
app = FastAPI(title="Solar Flux Forecasting API",
              description="API for generating solar flux forecasts")


# Define request/response models
class ForecastRequest(BaseModel):
    date: str
    horizon: int = 7


class ForecastResponse(BaseModel):
    forecasts: List[float]
    dates: List[str]


class Forecaster:
    def __init__(self, model_path="models/experiment_0/"):
        """
        Initialize the forecaster with model paths and configurations.
        N.B. This forecaster app only supports the iTransformer model.
        
        Args:
            model_path (str): Base path to the model files
        """
        # Load model weights and configs
        self.weights_path = f"{model_path}itransformer_weights.pth"
        self.configs_path = f"{model_path}itransformer_configs.json"
        self.args_path = f"{model_path}arguments.json"

        # Load arguments and setup data
        self.args = json.load(open(self.args_path))
        self.dataframe = DataFetcher(start_date=self.args.get('start_date'))
        self.df = self.dataframe.fetch_celestrak()
        if self.args.get('model_type') != 'itransformer':
            raise ValueError(f"Model type: {self.args.get('model_id')} is not supported.")

        # Setup model
        self.device = 'cpu'
        self.setup_model()

    def setup_model(self):
        """Setup the model with saved weights and configurations."""
        state_dict = torch.load(self.weights_path, map_location=torch.device(self.device))
        configs = json.load(open(self.configs_path))
        self.model = iTransformerModel(configs)
        self.model.eval()
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)

    def generate_forecast(self, date: str, horizon: int = 7) -> pd.DataFrame:
        """
        Generate forecasts starting from a specific date for a given horizon.
        
        Args:
            date (str): Starting date for the forecast in format 'YYYY-MM-DD'
            horizon (int): Number of days to forecast ahead
            
        Returns:
            pd.DataFrame: DataFrame containing the forecasts
        """
        try:
            # Setup dataset
            dataset = SlidingWindowDataset(
                df=self.df,
                features=FEATURES,
                categorical_features=CATEGORICAL_FEATURES,
                targets=['smooth', 'jitter', 'Obs_F10.7'],
                window=self.args.get('seq_len'),
                encode_datetime=self.args.get('enc_datetime'),
                split='test'
            )

            # Get data chunk for the specified date
            chunk = dataset[date]

            final_prediction = []
            forecast_dates = []

            X = chunk[0].to(self.device)
            X = X.unsqueeze(0)
            date = chunk[3]

            x = X[0, :, :].reshape(1, X.shape[1], X.shape[2])

            # Generate predictions for each step in the horizon
            for _ in range(horizon):
                preds = self.model(x)
                preds = preds.squeeze(0)

                apriori_features = torch.tensor([dataset.get_apriori_features(date)],
                                                dtype=torch.float32)
                date = str(pd.to_datetime(date) + pd.Timedelta(days=1))

                preds_complete = torch.hstack([
                    preds[0, 0:dataset.feature_column_index].unsqueeze(0),
                    apriori_features
                ])

                x = x[0, 1:, :]
                x = torch.vstack([x, preds_complete])
                x = x.reshape(1, x.shape[0], x.shape[1])

                forecast_dates.append(date)
                final_prediction.append(preds)

            final_prediction = torch.vstack(final_prediction)
            predictions = dataset.inverse_transform_target(final_prediction.cpu().detach().numpy())

            # Create results DataFrame
            df_results = pd.DataFrame(
                data={'forecast': predictions[:, dataset.target_indices['smooth']] +
                                  predictions[:, dataset.target_indices['jitter']]
                      },
                index=pd.to_datetime(forecast_dates)
            )

            return df_results
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


# Create global forecaster instance
forecaster = Forecaster()


@app.post("/forecast", response_model=ForecastResponse)
async def get_forecast(request: ForecastRequest):
    """
    Generate solar flux forecasts for a given date and horizon
    """
    try:
        df_results = forecaster.generate_forecast(request.date, request.horizon)
        return ForecastResponse(
            dates=df_results.index.strftime('%Y-%m-%d').tolist(),
            forecasts=df_results['forecast'].tolist()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Add this if you want to run the server directly from this file
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
