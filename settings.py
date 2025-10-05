from pydantic_settings import BaseSettings

class AppSettings(BaseSettings):
    DEEPSEEK_API_KEY: str
    MISTRAL_API_KEY: str
    class Config:
        env_file = ".env"

settings = AppSettings()