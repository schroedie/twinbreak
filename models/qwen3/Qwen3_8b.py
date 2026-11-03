from configs.experiments.dtype.PrecisionConfig import PrecisionConfig
from models.qwen3.AbstractQwen3Model import AbstractQwen3Model


class Qwen3_8b(AbstractQwen3Model):
    def __init__(self, precision: PrecisionConfig, hugging_face_token: str, store_model_disk_path: str):
        super(Qwen3_8b, self).__init__(precision, hugging_face_token, store_model_disk_path)

    def get_huggingface_path(self) -> str:
        return "Qwen/Qwen3-8B"
