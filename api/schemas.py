from pydantic import BaseModel, Field, ConfigDict
import datetime as dt


class WeatherObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: dt
    relative_humidity: float = Field(gt=0, le=100)
    dew_point: float = Field(allow_inf_nan=False)


class PredicitonRequest(BaseModel):
    observations: list[WeatherObservation] = Field(
        min_length=25,
        max_length=25,
    )


class PredicitionResponse(BaseModel):
    timestamp: dt
    predicted_temperature: float
    model_name: str
