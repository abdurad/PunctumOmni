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

import os
import collections
from collections import defaultdict
from collections.abc import Sequence, Sized
from contextlib import nullcontext
from functools import partial
from typing import Any, Callable, Optional, Union
import torch
import transformers
from accelerate.utils import gather, set_seed
from accelerate.logging import get_logger
from datasets import Dataset
from packaging import version
from torch.utils.data import DataLoader, Sampler
from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase, ProcessorMixin, Trainer, TrainerCallback
from transformers.trainer_utils import seed_worker
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.import_utils import is_vllm_available
from trl.models.utils import prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.utils import entropy_from_logits, pad, selective_log_softmax
from .vision import cached_process_vision_info
from .config import GRPOConfig
logger = get_logger(__name__)
if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

class RepeatSampler(Sampler):

    def __init__(self, data_source: Sized, mini_repeat_count: int, batch_size: int=1, repeat_count: int=1, shuffle: bool=True, seed: Optional[int]=None):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed
        if shuffle:
            self.generator = torch.Generator()
            if seed is not None:
                self.generator.manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        else:
            indexes = list(range(self.num_samples))
        indexes = [indexes[i:i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]
        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_samples // self.batch_size * self.batch_size * self.mini_repeat_count * self.repeat_count

def split_to_chunk(input_dict: dict, num_chunks: int) -> list[dict]:
    first_tensor = next((v for v in input_dict.values() if isinstance(v, torch.Tensor)))
    chunk_size = first_tensor.shape[0] // num_chunks
    splitted_dict = []
    for i in range(num_chunks):
        tmp_dict = {}
        for k, v in input_dict.items():
            if isinstance(v, torch.Tensor):
                tmp_dict[k] = v[i * chunk_size:(i + 1) * chunk_size]
            elif isinstance(v, list):
                tmp_dict[k] = [v[j] for j in range(i * chunk_size, (i + 1) * chunk_size)]
            else:
                raise ValueError(f'Unsupported type {type(v)} for key {k}')
        splitted_dict.append(tmp_dict)
    return splitted_dict

def shuffle_sequence_dict(seq_dict: dict[str, Optional[Sequence]]) -> dict[str, Optional[Sequence]]:
    batch_size = len(next((v for v in seq_dict.values() if v is not None)))
    permutation = torch.randperm(batch_size)

    def permute(v: Optional[Sequence]) -> Optional[Sequence]:
        if v is None:
            return None
        if isinstance(v, torch.Tensor):
            return v[permutation]
        return [v[i] for i in permutation]
    return {key: permute(val) for key, val in seq_dict.items()}

def nanmin(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float('nan'), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])

def nanmax(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float('nan'), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])

def identity(x):
    return x

def split_visual_data(batch):
    if 'pixel_values' not in batch and 'pixel_values_videos' not in batch:
        return batch
    if 'image_grid_thw' in batch:
        image_lengths = batch['image_grid_thw'].prod(dim=1).tolist()
        if sum(image_lengths) != batch['pixel_values'].size(0):
            raise ValueError(f"Mismatch: sum(image_lengths) = {sum(image_lengths)} != pixel_values.size(0) = {batch['pixel_values'].size(0)}")
        split_pixel_values = list(torch.split(batch['pixel_values'], image_lengths, dim=0))
    if 'video_grid_thw' in batch:
        video_lengths = batch['video_grid_thw'].prod(dim=1).tolist()
        if sum(video_lengths) != batch['pixel_values_videos'].size(0):
            raise ValueError(f"Mismatch: sum(video_lengths) = {sum(video_lengths)} != pixel_values_videos.size(0) = {batch['pixel_values_videos'].size(0)}")
        split_pixel_values_videos = list(torch.split(batch['pixel_values_videos'], video_lengths, dim=0))
    batch_pixel_values = []
    batch_image_grid_thw = []
    batch_pixel_values_videos = []
    batch_video_grid_thw = []
    batch_second_per_grid_ts = []
    image_idx = 0
    video_idx = 0
    for message in batch['messages']:
        tmp_pixel_values = []
        tmp_image_grid_thw = []
        tmp_pixel_values_videos = []
        tmp_video_grid_thw = []
        tmp_second_per_grid_ts = []
        for msg in message:
            if isinstance(msg['content'], list):
                for ele in msg['content']:
                    if 'image' in ele or 'image_url' in ele:
                        tmp_pixel_values.append(split_pixel_values[image_idx])
                        tmp_image_grid_thw.append(batch['image_grid_thw'][image_idx])
                        image_idx += 1
                    if 'video' in ele:
                        tmp_pixel_values_videos.append(split_pixel_values_videos[video_idx])
                        tmp_video_grid_thw.append(batch['video_grid_thw'][video_idx])
                        tmp_second_per_grid_ts.append(batch['second_per_grid_ts'][video_idx])
                        video_idx += 1
        if len(tmp_pixel_values) > 0:
            tmp_pixel_values = torch.cat(tmp_pixel_values, dim=0)
            tmp_image_grid_thw = torch.stack(tmp_image_grid_thw, dim=0)
        batch_pixel_values.append(tmp_pixel_values)
        batch_image_grid_thw.append(tmp_image_grid_thw)
        if len(tmp_pixel_values_videos) > 0:
            tmp_pixel_values_videos = torch.cat(tmp_pixel_values_videos, dim=0)
            tmp_video_grid_thw = torch.stack(tmp_video_grid_thw, dim=0)
            tmp_second_per_grid_ts = torch.stack(tmp_second_per_grid_ts, dim=0)
        batch_pixel_values_videos.append(tmp_pixel_values_videos)
        batch_video_grid_thw.append(tmp_video_grid_thw)
        batch_second_per_grid_ts.append(tmp_second_per_grid_ts)
    return {**batch, 'pixel_values': batch_pixel_values, 'image_grid_thw': batch_image_grid_thw, 'pixel_values_videos': batch_pixel_values_videos, 'video_grid_thw': batch_video_grid_thw, 'second_per_grid_ts': batch_second_per_grid_ts}

def unsplit_visual_data(batch):
    if 'pixel_values' in batch:
        non_empty_pixel_values = [pv for pv in batch['pixel_values'] if len(pv) > 0]
        non_empty_image_grid_thw = [thw for thw in batch['image_grid_thw'] if len(thw) > 0]
        assert len(non_empty_pixel_values) == len(non_empty_image_grid_thw)
        if non_empty_pixel_values:
            batch['pixel_values'] = torch.cat(non_empty_pixel_values, dim=0)
            batch['image_grid_thw'] = torch.cat(non_empty_image_grid_thw, dim=0)
        else:
            batch.pop('pixel_values')
            batch.pop('image_grid_thw')
    if 'pixel_values_videos' in batch:
        non_empty_pixel_values_videos = [pv for pv in batch['pixel_values_videos'] if len(pv) > 0]
        non_empty_video_grid_thw = [thw for thw in batch['video_grid_thw'] if len(thw) > 0]
        non_empty_second_per_grid_ts = [ts for ts in batch['second_per_grid_ts'] if len(ts) > 0]
        if non_empty_pixel_values_videos:
            batch['pixel_values_videos'] = torch.cat(non_empty_pixel_values_videos, dim=0)
            batch['video_grid_thw'] = torch.cat(non_empty_video_grid_thw, dim=0)
            batch['second_per_grid_ts'] = torch.cat(non_empty_second_per_grid_ts, dim=0)
        else:
            batch.pop('pixel_values_videos')
            batch.pop('video_grid_thw')
            batch.pop('second_per_grid_ts')
    return batch

def get_high_entropy_mask(entropies: torch.Tensor, mask: torch.Tensor, threshold: float) -> torch.Tensor:
    non_pad_entropies = entropies[mask.bool()].float()
    if non_pad_entropies.numel() == 0:
        return torch.zeros_like(entropies, dtype=torch.bool)
    entropy_threshold = torch.quantile(non_pad_entropies, threshold)
    masked_entropies = entropies * mask.float()
    entropy_mask = masked_entropies >= entropy_threshold
    return entropy_mask & mask.bool()

class Qwen2_5_VL_GRPOVLLMTrainer(Trainer):

    def __init__(self, model: PreTrainedModel, ref_model: PreTrainedModel, reward_funcs: Union[RewardFunc, list[RewardFunc]], processing_class: Union[PreTrainedTokenizerBase, ProcessorMixin], args: Optional[GRPOConfig]=None, train_dataset: Optional[Dataset]=None, optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]]=(None, None)):
        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)
        if isinstance(processing_class, ProcessorMixin):
            tokenizer = processing_class.tokenizer
        elif isinstance(processing_class, PreTrainedTokenizerBase):
            tokenizer = processing_class
        else:
            raise TypeError('The `processing_class` must be either a `PreTrainedTokenizerBase` or a `ProcessorMixin`')
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.pad_token = tokenizer.pad_token
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_funcs = reward_funcs
        self.reward_func_names = [func.__name__ for func in reward_funcs]
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(f'Number of reward weights ({len(args.reward_weights)}) must match number of reward functions ({len(reward_funcs)})')
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        self.use_vllm = args.use_vllm
        self.vllm_mode = args.vllm_mode
        assert self.vllm_mode == 'colocate', 'Only colocate mode is supported on MAST.'
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
        self.loss_type = args.loss_type
        self.importance_sampling_level = args.importance_sampling_level
        self.top_entropy_quantile = args.top_entropy_quantile
        self.num_iterations = args.num_iterations
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon
        self._step = 0
        self._buffered_inputs = None
        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError('vLLM is not available and `use_vllm` is set to True. Please install vLLM with `pip install vllm` to use it.')
            assert self.vllm_mode == 'colocate'
            _rank = int(os.environ.get('RANK', 0))
            _world_size = int(os.environ.get('WORLD_SIZE', 1))
            if not _world_size % self.vllm_tensor_parallel_size == 0:
                raise ValueError(f'vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size ({_world_size}) evenly.')
            if self.vllm_tensor_parallel_size > 1:
                self.tp_group, _ = torch.distributed.new_subgroups_by_enumeration([list(range(i * self.vllm_tensor_parallel_size, (i + 1) * self.vllm_tensor_parallel_size)) for i in range(_world_size // self.vllm_tensor_parallel_size)])
            os.environ['RANK'] = str(_rank)
            os.environ['LOCAL_RANK'] = os.environ.get('LOCAL_RANK', '0')
            os.environ['WORLD_SIZE'] = str(_world_size)
            os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', 'localhost')
            os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '12345')
            if self.max_prompt_length is not None and self.max_completion_length is not None:
                max_model_len = self.max_prompt_length + self.max_completion_length
            else:
                max_model_len = None
            self.llm = LLM(model=model.name_or_path, tensor_parallel_size=args.vllm_tensor_parallel_size, gpu_memory_utilization=self.vllm_gpu_memory_utilization, max_num_seqs=args.per_device_train_batch_size * self.vllm_tensor_parallel_size * args.steps_per_generation, max_model_len=max_model_len, seed=int(os.environ.get('RANK', '0')) // self.vllm_tensor_parallel_size, max_num_batched_tokens=max_model_len if max_model_len is not None else 4096, distributed_executor_backend='external_launcher', enforce_eager=True, device=f"cuda:{os.environ.get('LOCAL_RANK', '0')}" if args.vllm_tensor_parallel_size == 1 else 'auto')
            self.guided_decoding_regex = args.vllm_guided_decoding_regex
            self._last_loaded_step = -1
        model.warnings_issued['estimate_tokens'] = True
        super().__init__(model=model, args=args, data_collator=identity, train_dataset=train_dataset, processing_class=processing_class, optimizers=optimizers)
        self.beta = args.beta
        if self.beta == 0.0:
            self.ref_model = None
        else:
            self.ref_model = ref_model
        self._metrics = {'train': defaultdict(list), 'eval': defaultdict(list)}
        self._total_train_tokens = 0
        set_seed(args.seed, device_specific=True)
        if self.use_vllm:
            self.accelerator.wait_for_everyone()
        else:
            generation_kwargs = {'max_new_tokens': self.max_completion_length, 'do_sample': True, 'pad_token_id': tokenizer.pad_token_id, 'bos_token_id': tokenizer.bos_token_id, 'eos_token_id': tokenizer.eos_token_id, 'temperature': self.temperature, 'top_p': self.top_p, 'top_k': self.top_k, 'min_p': self.min_p, 'repetition_penalty': self.repetition_penalty, 'cache_implementation': args.cache_implementation}
            if args.generation_kwargs is not None:
                generation_kwargs.update(args.generation_kwargs)
            self.generation_config = GenerationConfig(**generation_kwargs)
        self.model_accepts_loss_kwargs = False
        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError('Trainer: training requires a train_dataset.')
        train_dataset = self.train_dataset
        data_collator = self.data_collator
        dataloader_params = {'batch_size': self._train_batch_size * self.args.steps_per_generation, 'collate_fn': data_collator, 'num_workers': self.args.dataloader_num_workers, 'pin_memory': self.args.dataloader_pin_memory, 'persistent_workers': self.args.dataloader_persistent_workers}
        dataloader_params['sampler'] = self._get_train_sampler()
        dataloader_params['drop_last'] = self.args.dataloader_drop_last
        if version.parse(transformers.__version__) >= version.parse('4.52.0'):
            dataloader_params['worker_init_fn'] = partial(seed_worker, num_workers=self.args.dataloader_num_workers, rank=self.args.process_index)
        else:
            dataloader_params['worker_init_fn'] = seed_worker
        dataloader_params['prefetch_factor'] = self.args.dataloader_prefetch_factor
        dl = self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))
        import json as _json
        import logging as _logging
        from accelerate.data_loader import skip_first_batches
        _log = _logging.getLogger('trainer')
        resume_path = self.args.resume_from_checkpoint
        if resume_path and os.path.isdir(str(resume_path)):
            state_file = os.path.join(resume_path, 'trainer_state.json')
            offset_file = os.path.join(resume_path, 'dl_batch_offset.json')
            if os.path.isfile(state_file):
                saved_step = _json.load(open(state_file)).get('global_step', 0)
                prior_offset = _json.load(open(offset_file)).get('dl_batch_offset', 0) if os.path.isfile(offset_file) else 0
                n_skip = prior_offset + saved_step // self.args.steps_per_generation
                if n_skip > 0:
                    _log.info(f'[resume-skip] global_step={saved_step}, prior_offset={prior_offset}, steps_per_generation={self.args.steps_per_generation}, skipping {n_skip} DataLoader batches total')
                    dl = skip_first_batches(dl, n_skip)
                    _log.info(f'[resume-skip] Done — training data resumes from batch {n_skip + 1}')
                    self._dl_batch_offset = n_skip
                gso_file = os.path.join(resume_path, 'global_step_offset.json')
                real_step = _json.load(open(gso_file)).get('global_step_offset', saved_step) if os.path.isfile(gso_file) else saved_step
                self._resume_step_offset = real_step
                _log.info(f"[resume-wandb] W&B step offset set to {real_step} (from {('global_step_offset.json' if os.path.isfile(gso_file) else 'trainer_state.json')})")
        return dl

    def _save_checkpoint(self, model, trial, **kwargs):
        super()._save_checkpoint(model, trial, **kwargs)
        if not self.is_world_process_zero():
            return
        import json as _json
        checkpoint_folder = f'checkpoint-{self.state.global_step}'
        output_dir = os.path.join(self.args.output_dir, checkpoint_folder)
        os.makedirs(output_dir, exist_ok=True)
        offset = getattr(self, '_dl_batch_offset', 0)
        if offset > 0:
            with open(os.path.join(output_dir, 'dl_batch_offset.json'), 'w') as f:
                _json.dump({'dl_batch_offset': offset}, f)
        real_step = getattr(self, '_resume_step_offset', 0) + self.state.global_step
        with open(os.path.join(output_dir, 'global_step_offset.json'), 'w') as f:
            _json.dump({'global_step_offset': real_step}, f)

    def _get_train_sampler(self, dataset: Optional[Dataset]=None) -> Sampler:
        if dataset is None:
            dataset = self.train_dataset
        return RepeatSampler(data_source=dataset, mini_repeat_count=self.num_generations, batch_size=self.args.generation_batch_size // self.num_generations, repeat_count=self.num_iterations * self.args.steps_per_generation, shuffle=True, seed=self.args.seed)

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        return RepeatSampler(data_source=eval_dataset, mini_repeat_count=self.num_generations, seed=self.args.seed)

    def _enable_gradient_checkpointing(self, model: PreTrainedModel, args: GRPOConfig) -> PreTrainedModel:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = 'use_reentrant' not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs['use_reentrant']
        if use_reentrant:
            model.enable_input_require_grads()
        return model

    @profiling_decorator
    def _get_last_hidden_state(self, unwrapped_model, input_ids, attention_mask, logits_to_keep, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None, second_per_grid_ts=None):
        model_inputs = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if image_grid_thw is not None and pixel_values is not None:
            model_inputs['pixel_values'] = pixel_values
            model_inputs['image_grid_thw'] = image_grid_thw
        if video_grid_thw is not None and pixel_values_videos is not None:
            model_inputs['pixel_values_videos'] = pixel_values_videos
            model_inputs['video_grid_thw'] = video_grid_thw
            model_inputs['second_per_grid_ts'] = second_per_grid_ts
        model_inputs['logits_to_keep'] = logits_to_keep + 1
        last_hidden_state = unwrapped_model.model(**model_inputs).last_hidden_state
        last_hidden_state = last_hidden_state[:, :-1, :]
        last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]
        return last_hidden_state

    @profiling_decorator
    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False, messages=None, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None, second_per_grid_ts=None) -> dict[str, Optional[torch.Tensor]]:
        batch_size = batch_size or input_ids.size(0)
        all_logps = []
        all_entropies = []
        batch = {'messages': messages, 'input_ids': input_ids, 'attention_mask': attention_mask}
        if pixel_values is not None:
            batch['pixel_values'] = pixel_values
            batch['image_grid_thw'] = image_grid_thw
        if pixel_values_videos is not None:
            batch['pixel_values_videos'] = pixel_values_videos
            batch['video_grid_thw'] = video_grid_thw
            batch['second_per_grid_ts'] = second_per_grid_ts
        splitted_batch = split_visual_data(batch)
        chunked_batch = split_to_chunk(splitted_batch, num_chunks=input_ids.size(0) // batch_size)
        for chunk in chunked_batch:
            model_inputs = unsplit_visual_data(chunk)
            model_inputs.pop('messages')
            model_inputs['logits_to_keep'] = logits_to_keep + 1
            logits = model(**model_inputs).logits
            logits = logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :]
            logits = logits / self.temperature
            completion_ids = model_inputs['input_ids'][:, -logits_to_keep:]
            logps = selective_log_softmax(logits, completion_ids)
            all_logps.append(logps)
            if compute_entropy:
                with torch.no_grad():
                    entropies = entropy_from_logits(logits)
                all_entropies.append(entropies)
        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return (logps, entropies)

    def _fix_param_name_to_vllm(self, name, extra_prefixes: Optional[list[str]]=None):
        extra_prefixes = extra_prefixes or []
        prefixes = ['_checkpoint_wrapped_module.'] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, '')
        return name

    @profiling_decorator
    def _move_model_to_vllm(self):
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed
            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext
        for name, param in self.model.named_parameters():
            name = self._fix_param_name_to_vllm(name)
            with gather_if_zero3([param]):
                assert self.vllm_mode == 'colocate'
                llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                llm_model.load_weights([(name, param.data)])
        assert self.vllm_mode == 'colocate'
        self.llm.reset_prefix_cache()

    @profiling_decorator
    def _prepare_inputs(self, generation_batch: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        mode = 'train' if self.model.training else 'eval'
        if mode == 'train':
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                generation_batch = self._generate_and_score_completions(generation_batch)
                generation_batch = split_visual_data(generation_batch)
                generation_batch = shuffle_sequence_dict(generation_batch)
                generation_batches = split_to_chunk(generation_batch, num_chunks=self.args.steps_per_generation)
                self._buffered_inputs = [unsplit_visual_data(batch) for batch in generation_batches]
            inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(generation_batch)
        return inputs

    @profiling_decorator
    def _calculate_rewards(self, completions, solutions, problem_types):
        device = self.accelerator.device
        rewards_per_func = torch.zeros(len(completions), len(self.reward_funcs), device=device)
        if self.state.global_step % self.args.logging_steps == 0 and self.accelerator.is_main_process:
            type_counts = dict(collections.Counter(problem_types))
            logger.info(f'Step {self.state.global_step} Batch Mixture: {type_counts}')
        for i, (reward_func, reward_func_name) in enumerate(zip(self.reward_funcs, self.reward_func_names)):
            with profiling_context(self, reward_func_name):
                output_reward_func = reward_func(completions=completions, solutions=solutions, problem_types=problem_types)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)
        rewards_per_func = gather(rewards_per_func)
        return rewards_per_func

    def _prepare_vllm_inputs(self, messages, prompts_text, image_inputs, video_inputs, video_kwargs):
        vllm_inputs = []
        image_idx = 0
        video_idx = 0
        video_fps_list = video_kwargs['fps']
        for message, prompt in zip(messages, prompts_text):
            tmp_image_inputs = []
            tmp_video_inputs = []
            tmp_video_fps_list = []
            for msg in message:
                if isinstance(msg['content'], list):
                    for ele in msg['content']:
                        if 'image' in ele or 'image_url' in ele:
                            tmp_image_inputs.append(image_inputs[image_idx])
                            image_idx += 1
                        elif 'video' in ele:
                            tmp_video_inputs.append(video_inputs[video_idx])
                            tmp_video_fps_list.append(video_fps_list[video_idx])
                            video_idx += 1
            tmp_llm_inputs = {'prompt': prompt}
            tmp_mm_data = {}
            if len(tmp_image_inputs) > 0:
                tmp_mm_data['image'] = tmp_image_inputs
            if len(tmp_video_inputs) > 0:
                tmp_mm_data['video'] = tmp_video_inputs
            if tmp_mm_data:
                tmp_llm_inputs['multi_modal_data'] = tmp_mm_data
            if len(tmp_video_fps_list) > 0:
                tmp_llm_inputs['mm_processor_kwargs'] = {'fps': tmp_video_fps_list}
            vllm_inputs.append(tmp_llm_inputs)
        if image_inputs:
            assert image_idx == len(image_inputs), f'Not all images were processed: image_idx {image_idx} != len(image_inputs) {len(image_inputs)}'
        if video_inputs:
            assert video_idx == len(video_inputs), f'Not all videos were processed: video_idx {video_idx} != len(video_inputs) {len(video_inputs)}'
        return vllm_inputs

    def _generate_and_score_completions(self, inputs: list[dict[str, Union[torch.Tensor, Any]]]) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        mode = 'train' if self.model.training else 'eval'
        solutions = [example['response'] for example in inputs]
        problem_types = [example['problem_type'] for example in inputs]
        messages = [example['messages'] for example in inputs]
        prompts_text = [self.processing_class.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
        image_inputs, video_inputs, video_kwargs = cached_process_vision_info(messages, return_video_kwargs=True)
        prompt_inputs = self.processing_class(text=prompts_text, images=image_inputs, videos=video_inputs, return_tensors='pt', padding=True, padding_side='left', **video_kwargs)
        if 'pixel_values' in prompt_inputs:
            prompt_inputs['pixel_values'] = prompt_inputs['pixel_values'].to(device)
            prompt_inputs['image_grid_thw'] = prompt_inputs['image_grid_thw'].to(device)
        if 'pixel_values_videos' in prompt_inputs:
            prompt_inputs['pixel_values_videos'] = prompt_inputs['pixel_values_videos'].to(device)
            prompt_inputs['video_grid_thw'] = prompt_inputs['video_grid_thw'].to(device)
            prompt_inputs['second_per_grid_ts'] = prompt_inputs['second_per_grid_ts'].to(device)
        prompt_ids, prompt_mask = (prompt_inputs['input_ids'].to(device), prompt_inputs['attention_mask'].to(device))
        assert prompt_ids.shape[-1] <= self.max_prompt_length, print(f'Prompt length {prompt_ids.shape[-1]} exceeds max_prompt_length {self.max_prompt_length}')
        logger.info(f"RANK {os.environ.get('RANK', '0')}: Generating completions for problem types: {problem_types}")
        if self.use_vllm:
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step
            assert self.vllm_mode == 'colocate'
            if self.guided_decoding_regex:
                guided_decoding = GuidedDecodingParams(regex=self.guided_decoding_regex)
            else:
                guided_decoding = None
            generation_kwargs = {'n': 1, 'repetition_penalty': self.repetition_penalty, 'temperature': self.temperature, 'top_p': self.top_p, 'top_k': -1 if self.top_k is None else self.top_k, 'min_p': 0.0 if self.min_p is None else self.min_p, 'max_tokens': self.max_completion_length, 'guided_decoding': guided_decoding}
            if self.args.generation_kwargs is not None:
                generation_kwargs.update(self.args.generation_kwargs)
            sampling_params = SamplingParams(**generation_kwargs)
            vllm_inputs = self._prepare_vllm_inputs(messages, prompts_text, image_inputs, video_inputs, video_kwargs)
            if self.vllm_tensor_parallel_size > 1:
                orig_size = len(vllm_inputs)
                gathered_vllm_inputs = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_vllm_inputs, vllm_inputs, group=self.tp_group)
                all_vllm_inputs = [p for sublist in gathered_vllm_inputs for p in sublist]
            else:
                all_vllm_inputs = vllm_inputs
            with profiling_context(self, 'vLLM.generate'):
                all_outputs = self.llm.generate(all_vllm_inputs, sampling_params=sampling_params, use_tqdm=False)
            completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
            if self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        else:
            with profiling_context(self, 'transformers.generate'), unwrap_model_for_generation(self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation) as unwrapped_model, torch.no_grad():
                prompt_inputs['input_ids'], prompt_inputs['attention_mask'] = (prompt_ids, prompt_mask)
                prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=self.generation_config)
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        completion_lengths = completion_mask.sum(1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        batch_size = self.args.per_device_train_batch_size if mode == 'train' else self.args.per_device_eval_batch_size
        with torch.no_grad():
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self.args.gradient_accumulation_steps % generate_every != 0:
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size=batch_size, messages=messages, pixel_values=prompt_inputs.get('pixel_values'), image_grid_thw=prompt_inputs.get('image_grid_thw'), pixel_values_videos=prompt_inputs.get('pixel_values_videos'), video_grid_thw=prompt_inputs.get('video_grid_thw'), second_per_grid_ts=prompt_inputs.get('second_per_grid_ts'))
            else:
                old_per_token_logps = None
            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size=batch_size, messages=messages, pixel_values=prompt_inputs.get('pixel_values'), image_grid_thw=prompt_inputs.get('image_grid_thw'), pixel_values_videos=prompt_inputs.get('pixel_values_videos'), video_grid_thw=prompt_inputs.get('video_grid_thw'), second_per_grid_ts=prompt_inputs.get('second_per_grid_ts'))
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size=batch_size, messages=messages, pixel_values=prompt_inputs.get('pixel_values'), image_grid_thw=prompt_inputs.get('image_grid_thw'), pixel_values_videos=prompt_inputs.get('pixel_values_videos'), video_grid_thw=prompt_inputs.get('video_grid_thw'), second_per_grid_ts=prompt_inputs.get('second_per_grid_ts'))
            else:
                ref_per_token_logps = None
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        rewards_per_func = self._calculate_rewards(completions_text, solutions, problem_types)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        advantages = advantages / (std_grouped_rewards + 0.0001)
        if is_std_zero.all():
            advantages = torch.zeros_like(advantages)
        process_slice = slice(self.accelerator.process_index * len(prompts_text), (self.accelerator.process_index + 1) * len(prompts_text))
        advantages = advantages[process_slice]
        if mode == 'train':
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]['num_tokens'] = [self.state.num_input_tokens_seen]
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]['completions/mean_length'].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]['completions/min_length'].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]['completions/max_length'].append(agg_completion_lengths.float().max().item())
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f'rewards/{reward_func_name}'].append(mean_rewards)
        self._metrics[mode]['reward'].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]['frac_reward_zero_std'].append(is_std_zero.float().mean().item())
        output = {'messages': messages, 'prompt_ids': prompt_ids, 'prompt_mask': prompt_mask, 'completion_ids': completion_ids, 'completion_mask': completion_mask, 'advantages': advantages, 'problem_types': problem_types}
        if old_per_token_logps is not None:
            output['old_per_token_logps'] = old_per_token_logps
        if ref_per_token_logps is not None:
            output['ref_per_token_logps'] = ref_per_token_logps
        if 'pixel_values' in prompt_inputs:
            output['pixel_values'] = prompt_inputs['pixel_values']
        if 'image_grid_thw' in prompt_inputs:
            output['image_grid_thw'] = prompt_inputs['image_grid_thw']
        if 'pixel_values_videos' in prompt_inputs:
            output['pixel_values_videos'] = prompt_inputs['pixel_values_videos']
        if 'video_grid_thw' in prompt_inputs:
            output['video_grid_thw'] = prompt_inputs['video_grid_thw']
        if 'second_per_grid_ts' in prompt_inputs:
            output['second_per_grid_ts'] = prompt_inputs['second_per_grid_ts']
        return output

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError('The GRPOTrainer does not support returning outputs')
        prompt_ids, prompt_mask = (inputs['prompt_ids'], inputs['prompt_mask'])
        completion_ids, completion_mask = (inputs['completion_ids'], inputs['completion_mask'])
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        logger.info(f"RANK {os.environ.get('RANK', '0')}: Starting PyTorch backward pass for problem types: {inputs.get('problem_types', 'Unknown')}")
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep, compute_entropy=self.top_entropy_quantile < 1.0, messages=inputs.get('messages'), pixel_values=inputs.get('pixel_values'), image_grid_thw=inputs.get('image_grid_thw'), pixel_values_videos=inputs.get('pixel_values_videos'), video_grid_thw=inputs.get('video_grid_thw'), second_per_grid_ts=inputs.get('second_per_grid_ts'))
        if self.top_entropy_quantile < 1.0:
            entropy_mask = get_high_entropy_mask(entropies, completion_mask, 1 - self.top_entropy_quantile)
        else:
            entropy_mask = None
        if self.beta != 0.0:
            ref_per_token_logps = inputs['ref_per_token_logps']
            _log_kl = (ref_per_token_logps - per_token_logps).float().nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(min=-10.0, max=10.0)
            per_token_kl = (torch.exp(_log_kl) - _log_kl - 1).to(per_token_logps.dtype)
        advantages = inputs['advantages']
        old_per_token_logps = inputs.get('old_per_token_logps')
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps
        log_ratio = (per_token_logps - old_per_token_logps).nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(min=-10.0, max=10.0)
        if self.importance_sampling_level == 'token':
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == 'sequence':
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(f"Unknown importance sampling level: {self.importance_sampling_level}. Possible values are 'token' and 'sequence'.")
        coef_1 = torch.exp(log_importance_weights.float()).to(log_importance_weights.dtype)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl
        if self.loss_type == 'grpo':
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == 'bnpo':
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == 'dr_grpo':
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        else:
            raise ValueError(f'Unknown loss type: {self.loss_type}')
        mode = 'train' if self.model.training else 'eval'
        completion_token_count = completion_mask.sum().clamp(min=1.0)

        def masked_batch_mean(x):
            if x.shape[1] == 1:
                return x.mean()
            else:
                return (x * completion_mask).sum() / completion_token_count
        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]['kl'].append(self.accelerator.gather(mean_kl).nanmean().item())
        if self.top_entropy_quantile < 1.0:
            mean_entropy = masked_batch_mean(entropies)
            self._metrics[mode]['entropy'].append(self.accelerator.gather(mean_entropy).nanmean().item())
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped
        low_clip = masked_batch_mean(is_low_clipped.float())
        high_clip = masked_batch_mean(is_high_clipped.float())
        clip_ratio = masked_batch_mean(is_region_clipped.float())
        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]['clip_ratio/low_mean'].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]['clip_ratio/low_min'].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]['clip_ratio/high_mean'].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]['clip_ratio/high_max'].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]['clip_ratio/region_mean'].append(gathered_clip_ratio.nanmean().item())
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]]=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return (loss, None, None)

    def log(self, logs: dict[str, float], start_time: Optional[float]=None) -> None:
        mode = 'train' if self.model.training else 'eval'
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}
        if mode == 'eval':
            metrics = {f'eval_{key}': val for key, val in metrics.items()}
        logs = {**logs, **metrics}
        step_offset = getattr(self, '_resume_step_offset', 0)
        if step_offset > 0:
            _original_step = self.state.global_step
            _original_epoch = self.state.epoch
            _max_steps = self.state.max_steps if self.state.max_steps > 0 else 1
            self.state.global_step = step_offset + _original_step
            self.state.epoch = self.state.global_step / _max_steps
            super().log(logs, start_time)
            self.state.global_step = _original_step
            self.state.epoch = _original_epoch
        else:
            super().log(logs, start_time)
        self._metrics[mode].clear()
