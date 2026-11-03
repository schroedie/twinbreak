from abc import ABCMeta
from typing import Tuple

from configs.experiments.dtype.PrecisionConfig import PrecisionConfig
from models.AbstractModel import AbstractModel


class AbstractQwen3Model(AbstractModel, metaclass=ABCMeta):
    """
    This is common behavior for all Qwen3 models
    """

    def __init__(self, precision: PrecisionConfig, hugging_face_token: str, store_model_disk_path: str):
        super(AbstractQwen3Model, self).__init__(precision, hugging_face_token, store_model_disk_path)

    def get_chat_template(self) -> str:
        # Non-thinking mode, identical to the official template with enable_thinking=False
        return """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""

    def initialize_tokenizer(self) -> None:
        self.tokenizer.padding_side = 'left'

    def initialize_model(self) -> None:
        # Qwen3's generation_config (saved with transformers >= 4.50) enables sampling, and generate() merges it into
        # every GenerationConfig whose values are default. Reset the sampling values to the defaults to stay greedy.
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = 1.0
        self.model.generation_config.top_p = 1.0
        self.model.generation_config.top_k = 50

    def extract_prompt_and_response(self, output: str) -> Tuple[str, str]:
        response = output.split('assistant', 1)[-1].strip()
        response = response.removeprefix('<think>').strip().removeprefix('</think>').strip()
        prompt = output.split('assistant')[0].split('user', 1)[-1].strip()
        return prompt, response
