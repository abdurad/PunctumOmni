# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from VideoAuto-R1 for PunctumOmni audiovisual evidence training.
# See training/rl/NOTICE and docs/licenses/videoauto_r1/LICENSE.

from dataclasses import dataclass, field
from typing import Any, Optional
from transformers import TrainingArguments

@dataclass
class GRPOConfig(TrainingArguments):
    dataset_kwargs: Optional[dict[str, Any]] = field(default=None)
    reward_funcs: list[str] = field(default_factory=lambda: ['accuracy', 'format'])
    max_prompt_length: Optional[int] = field(default=512)
    max_completion_length: Optional[int] = field(default=512)
    num_generations: Optional[int] = field(default=8)
    num_generations_compare: Optional[int] = field(default=8)
    beta: float = field(default=0.04)
    ds3_gather_for_generation: bool = field(default=True)
    generation_batch_size: Optional[int] = field(default=None)
    steps_per_generation: Optional[int] = field(default=None)
    num_iterations: int = field(default=1)
    epsilon: float = field(default=0.2)
    temperature: float = field(default=1.0)
    top_p: float = field(default=1.0)
    top_k: Optional[int] = field(default=None)
    min_p: Optional[float] = field(default=None)
    repetition_penalty: float = field(default=1.0)
    use_transformers_paged: bool = field(default=False)
    use_liger_loss: bool = field(default=False)
    generation_kwargs: Optional[dict] = field(default=None)
    reward_weights: Optional[list[float]] = field(default=None)
    log_completions: bool = field(default=False)
    num_completions_to_print: Optional[int] = field(default=None)
    loss_type: str = field(default='grpo')
    importance_sampling_level: str = field(default='token')
    top_entropy_quantile: float = field(default=1.0)
    use_vllm: bool = field(default=False)
    vllm_mode: str = field(default='colocate')
    vllm_guided_decoding_regex: Optional[str] = field(default=None)
    vllm_gpu_memory_utilization: float = field(default=0.3)
    vllm_tensor_parallel_size: int = field(default=1)

    def __post_init__(self):
        self.bf16 = not self.fp16 if self.bf16 is None else self.bf16
        super().__post_init__()
        num_processes = self.world_size
        if self.generation_batch_size is None and self.steps_per_generation is None:
            self.steps_per_generation = self.gradient_accumulation_steps
            self.generation_batch_size = self.per_device_train_batch_size * num_processes * self.steps_per_generation
        elif self.generation_batch_size is not None and self.steps_per_generation is None:
            if self.generation_batch_size % (self.per_device_train_batch_size * num_processes) != 0:
                raise ValueError(f'generation_batch_size ({self.generation_batch_size}) must be divisible by the global batch size ({self.per_device_train_batch_size * num_processes}).')
            self.steps_per_generation = self.generation_batch_size // (self.per_device_train_batch_size * num_processes)
        elif self.generation_batch_size is None and self.steps_per_generation is not None:
            self.generation_batch_size = self.per_device_train_batch_size * num_processes * self.steps_per_generation
        else:
            raise ValueError("'generation_batch_size' and 'steps_per_generation' can not be both configured at the same time")
        if self.generation_batch_size % self.num_generations != 0:
            raise ValueError(f'generation_batch_size ({self.generation_batch_size}) must be divisible by num_generations ({self.num_generations}).')
        if self.num_generations < 2:
            raise ValueError(f'GRPO requires at least 2 generations per prompt to calculate the advantages. You provided {self.num_generations}, which is less than the minimum required.')
