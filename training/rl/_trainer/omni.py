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
from contextlib import nullcontext
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Sampler
from transformers import TrainerCallback
from trl.extras.profiling import profiling_decorator
try:
    import vllm.sampling_params as _vllm_sp
    if not hasattr(_vllm_sp, 'GuidedDecodingParams'):
        _vllm_sp.GuidedDecodingParams = None
except ImportError:
    pass
try:
    import inspect
    import vllm as _vllm
    from vllm.engine.arg_utils import EngineArgs as _EngineArgs
    if 'device' not in inspect.signature(_EngineArgs.__init__).parameters:
        _orig_llm_init = _vllm.LLM.__init__

        def _patched_llm_init(self, *args, **kwargs):
            kwargs.pop('device', None)
            _orig_llm_init(self, *args, **kwargs)
        _vllm.LLM.__init__ = _patched_llm_init
except (ImportError, AttributeError):
    pass
if os.environ.get('VIDEOAUTO_R1_DS_INIT_TRACE', '0') == '1':
    try:
        import deepspeed as _ds_trace_mod
        _orig_ds_initialize = _ds_trace_mod.initialize

        def _traced_ds_initialize(*args, **kwargs):
            _cfg = kwargs.get('config')
            _rank = os.environ.get('RANK', '?')
            try:
                _prefetch = _cfg.get('zero_optimization', {}).get('stage3_prefetch_bucket_size') if _cfg else None
            except Exception as _e:
                _prefetch = f'<error reading: {_e}>'
            _model_arg = kwargs.get('model') or (args[0] if args else None)
            _model_cls = type(_model_arg).__name__ if _model_arg is not None else '?'
            print(f'[RANK {_rank}] [VIDEOAUTO_R1_DS_INIT_TRACE] deepspeed.initialize() called for model_cls={_model_cls} stage3_prefetch_bucket_size={_prefetch!r}', flush=True)
            return _orig_ds_initialize(*args, **kwargs)
        _ds_trace_mod.initialize = _traced_ds_initialize
    except (ImportError, AttributeError):
        pass
from .grpo import Qwen2_5_VL_GRPOVLLMTrainer
from . import grpo as _base_mod
from .vision import cached_process_vision_info
try:
    from copy import deepcopy as _ds_deepcopy

    def _prepare_deepspeed_no_ref_prefetch(model, accelerator):
        import deepspeed as _deepspeed_mod
        print(f"[RANK {os.environ.get('RANK', '?')}] [VIDEOAUTO_R1_PREPARE_DEEPSPEED_PATCH] _prepare_deepspeed_no_ref_prefetch CALLED for model_cls={type(model).__name__}", flush=True)
        deepspeed_plugin = accelerator.state.deepspeed_plugin
        config_kwargs = _ds_deepcopy(deepspeed_plugin.deepspeed_config)
        stage = config_kwargs['zero_optimization']['stage']
        if model is not None:
            hidden_size = max(model.config.hidden_sizes) if getattr(model.config, 'hidden_sizes', None) else getattr(model.config, 'hidden_size', None)
            if hidden_size is not None and stage == 3:
                config_kwargs['zero_optimization']['reduce_bucket_size'] = hidden_size * hidden_size
                config_kwargs['zero_optimization']['stage3_param_persistence_threshold'] = 10 * hidden_size
                config_kwargs['zero_optimization']['stage3_prefetch_bucket_size'] = 0
        if stage != 3:
            config_kwargs['zero_optimization']['stage'] = 0
        print(f"[RANK {os.environ.get('RANK', '?')}] [VIDEOAUTO_R1_PREPARE_DEEPSPEED_PATCH] about to call deepspeed.initialize with stage3_prefetch_bucket_size={config_kwargs['zero_optimization'].get('stage3_prefetch_bucket_size')!r}", flush=True)
        model, *_ = _deepspeed_mod.initialize(model=model, config=config_kwargs)
        model.eval()
        return model
    _base_mod.prepare_deepspeed = _prepare_deepspeed_no_ref_prefetch
    print(f"[RANK {os.environ.get('RANK', '?')}] [VIDEOAUTO_R1_PREPARE_DEEPSPEED_PATCH] patch installed, _base_mod.prepare_deepspeed is now {_base_mod.prepare_deepspeed.__qualname__}", flush=True)
except (ImportError, AttributeError) as _e:
    print(f"[RANK {os.environ.get('RANK', '?')}] [VIDEOAUTO_R1_PREPARE_DEEPSPEED_PATCH] PATCH FAILED TO INSTALL: {type(_e).__name__}: {_e}", flush=True)
try:
    import librosa
except ImportError:
    librosa = None
AUDIO_SAMPLE_RATE = 16000
AUDIO_MAX_SECONDS = 600.0
LONG_REASONING_PROBLEM_TYPES = frozenset({'math'})
LONG_REASONING_MAX_COMPLETION_TOKENS = 2048

def _load_waveform(audio_path: str) -> np.ndarray:
    if librosa is None:
        raise ImportError("librosa is required to load audio for audiovisual GRPO training.")
    waveform, _ = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE, mono=True, duration=AUDIO_MAX_SECONDS)
    return waveform.astype(np.float32)

def _split_visual_data_omni(batch):
    has_image = 'pixel_values' in batch
    has_video = 'pixel_values_videos' in batch
    has_audio = 'input_features' in batch
    if not (has_image or has_video or has_audio):
        return batch
    result = dict(batch)
    if has_image:
        image_lengths = batch['image_grid_thw'].prod(dim=1).tolist()
        if sum(image_lengths) != batch['pixel_values'].size(0):
            raise ValueError(f"Mismatch: sum(image_lengths) = {sum(image_lengths)} != pixel_values.size(0) = {batch['pixel_values'].size(0)}")
        split_pixel_values = list(torch.split(batch['pixel_values'], image_lengths, dim=0))
    if has_video:
        video_lengths = batch['video_grid_thw'].prod(dim=1).tolist()
        if sum(video_lengths) != batch['pixel_values_videos'].size(0):
            raise ValueError(f"Mismatch: sum(video_lengths) = {sum(video_lengths)} != pixel_values_videos.size(0) = {batch['pixel_values_videos'].size(0)}")
        split_pixel_values_videos = list(torch.split(batch['pixel_values_videos'], video_lengths, dim=0))
    audio_sample_mask = batch.get('audio_sample_mask')
    if has_audio:
        if audio_sample_mask is None:
            raise ValueError('input_features present but audio_sample_mask is missing')
        if batch['input_features'].size(0) != sum(audio_sample_mask):
            raise ValueError(f"Mismatch: input_features rows ({batch['input_features'].size(0)}) != sum(audio_sample_mask) ({sum(audio_sample_mask)})")
        split_input_features = list(torch.split(batch['input_features'], 1, dim=0))
        split_feature_attention_mask = list(torch.split(batch['feature_attention_mask'], 1, dim=0))
    batch_pixel_values, batch_image_grid_thw = ([], [])
    batch_pixel_values_videos, batch_video_grid_thw, batch_video_second_per_grid = ([], [], [])
    batch_input_features, batch_feature_attention_mask = ([], [])
    image_idx = video_idx = audio_idx = 0
    for sample_idx, message in enumerate(batch['messages']):
        tmp_pixel_values, tmp_image_grid_thw = ([], [])
        tmp_pixel_values_videos, tmp_video_grid_thw, tmp_video_second_per_grid = ([], [], [])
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
                        tmp_video_second_per_grid.append(batch['video_second_per_grid'][video_idx])
                        video_idx += 1
        if len(tmp_pixel_values) > 0:
            tmp_pixel_values = torch.cat(tmp_pixel_values, dim=0)
            tmp_image_grid_thw = torch.stack(tmp_image_grid_thw, dim=0)
        batch_pixel_values.append(tmp_pixel_values)
        batch_image_grid_thw.append(tmp_image_grid_thw)
        if len(tmp_pixel_values_videos) > 0:
            tmp_pixel_values_videos = torch.cat(tmp_pixel_values_videos, dim=0)
            tmp_video_grid_thw = torch.stack(tmp_video_grid_thw, dim=0)
            tmp_video_second_per_grid = torch.stack(tmp_video_second_per_grid, dim=0)
        batch_pixel_values_videos.append(tmp_pixel_values_videos)
        batch_video_grid_thw.append(tmp_video_grid_thw)
        batch_video_second_per_grid.append(tmp_video_second_per_grid)
        if has_audio and audio_sample_mask[sample_idx]:
            batch_input_features.append(split_input_features[audio_idx])
            batch_feature_attention_mask.append(split_feature_attention_mask[audio_idx])
            audio_idx += 1
        else:
            batch_input_features.append([])
            batch_feature_attention_mask.append([])
    result['pixel_values'] = batch_pixel_values
    result['image_grid_thw'] = batch_image_grid_thw
    result['pixel_values_videos'] = batch_pixel_values_videos
    result['video_grid_thw'] = batch_video_grid_thw
    result['video_second_per_grid'] = batch_video_second_per_grid
    if has_audio:
        result['input_features'] = batch_input_features
        result['feature_attention_mask'] = batch_feature_attention_mask
    return result

def _unsplit_visual_data_omni(batch):
    if 'pixel_values' in batch:
        non_empty_pv = [pv for pv in batch['pixel_values'] if len(pv) > 0]
        non_empty_thw = [t for t in batch['image_grid_thw'] if len(t) > 0]
        assert len(non_empty_pv) == len(non_empty_thw)
        if non_empty_pv:
            batch['pixel_values'] = torch.cat(non_empty_pv, dim=0)
            batch['image_grid_thw'] = torch.cat(non_empty_thw, dim=0)
        else:
            batch.pop('pixel_values')
            batch.pop('image_grid_thw')
    if 'pixel_values_videos' in batch:
        non_empty_pvv = [pv for pv in batch['pixel_values_videos'] if len(pv) > 0]
        non_empty_vthw = [t for t in batch['video_grid_thw'] if len(t) > 0]
        non_empty_vspg = [t for t in batch['video_second_per_grid'] if len(t) > 0]
        if non_empty_pvv:
            batch['pixel_values_videos'] = torch.cat(non_empty_pvv, dim=0)
            batch['video_grid_thw'] = torch.cat(non_empty_vthw, dim=0)
            batch['video_second_per_grid'] = torch.cat(non_empty_vspg, dim=0)
        else:
            batch.pop('pixel_values_videos')
            batch.pop('video_grid_thw')
            batch.pop('video_second_per_grid')
    if 'input_features' in batch:
        non_empty_if = [f for f in batch['input_features'] if len(f) > 0]
        non_empty_fam = [m for m in batch['feature_attention_mask'] if len(m) > 0]
        if non_empty_if:
            batch['input_features'] = torch.cat(non_empty_if, dim=0)
            batch['feature_attention_mask'] = torch.cat(non_empty_fam, dim=0)
        else:
            batch.pop('input_features')
            batch.pop('feature_attention_mask')
    return batch
_base_mod.split_visual_data = _split_visual_data_omni
_base_mod.unsplit_visual_data = _unsplit_visual_data_omni
_orig_LLM = _base_mod.LLM

def _LLM_with_mm_cache_disabled(*args, **kwargs):
    import inspect
    from vllm.engine.arg_utils import EngineArgs
    if 'mm_processor_cache_gb' in inspect.signature(EngineArgs.__init__).parameters:
        kwargs.setdefault('mm_processor_cache_gb', 0)
    return _orig_LLM(*args, **kwargs)
_base_mod.LLM = _LLM_with_mm_cache_disabled
if os.environ.get('VIDEOAUTO_R1_FORCE_DS_TRACE_RECORD', '0') == '1':
    try:
        from deepspeed.runtime.zero.partitioned_param_coordinator import PartitionedParameterCoordinator, ZeRoTraceMode
        _orig_reset_step = PartitionedParameterCoordinator.reset_step

        def _reset_step_always_record(self):
            _orig_reset_step(self)
            self._PartitionedParameterCoordinator__trace_mode = ZeRoTraceMode.RECORD
            self._PartitionedParameterCoordinator__submodule_order = list(self._PartitionedParameterCoordinator__submodule_order)
            self._PartitionedParameterCoordinator__param_order = list(self._PartitionedParameterCoordinator__param_order)
        PartitionedParameterCoordinator.reset_step = _reset_step_always_record
        print('[VIDEOAUTO_R1_FORCE_DS_TRACE_RECORD=1] Patched PartitionedParameterCoordinator.reset_step to force RECORD mode (with fresh mutable trace lists) after every step -- ZeRO-3 will re-record and cross-rank-assert its module trace every step instead of freezing it after step 0.', flush=True)
    except ImportError as e:
        print(f'[VIDEOAUTO_R1_FORCE_DS_TRACE_RECORD=1] Patch FAILED: {e}', flush=True)

class ModalityAwareRepeatSampler(Sampler):

    def __init__(self, data_source, mini_repeat_count: int, batch_size: int=1, repeat_count: int=1, shuffle: bool=True, seed: Optional[int]=None, pool_ratios: Optional[dict]=None):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.shuffle = shuffle
        self.seed = seed
        self.pool_ratios = pool_ratios
        list_data_dict = getattr(data_source, 'list_data_dict', None)
        if list_data_dict is None:
            raise TypeError(f'ModalityAwareRepeatSampler requires a dataset exposing list_data_dict (LazyGRPODataset) to determine per-example audio_path/problem_type -- got {type(data_source).__name__}')
        self._pools: dict = {}
        for i, ex in enumerate(list_data_dict):
            key = self._pool_key(ex)
            self._pools.setdefault(key, []).append(i)
        self._pool_keys = sorted(self._pools.keys())
        if not self._pools:
            raise ValueError('ModalityAwareRepeatSampler found zero examples in the dataset.')
        self.num_samples = len(list_data_dict)
        if shuffle:
            self.generator = torch.Generator()
            if seed is not None:
                self.generator.manual_seed(seed)

    @staticmethod
    def _has_visual_content(ex):
        for msg in ex.get('messages', []) or []:
            content = msg.get('content') if isinstance(msg, dict) else None
            if not isinstance(content, list):
                continue
            for item in content:
                if isinstance(item, dict) and item.get('type') in ('image', 'video'):
                    return True
        return False

    @staticmethod
    def _pool_key(ex):
        has_audio = ex.get('audio_path') is not None
        has_visual = ModalityAwareRepeatSampler._has_visual_content(ex)
        is_long_reasoning = ex.get('problem_type') == 'math'
        return (has_audio, has_visual, is_long_reasoning)

    def _pool_chunks(self, pool_indices, num_chunks):
        if num_chunks <= 0 or not pool_indices:
            return []
        chunks = []
        remaining = []
        while len(chunks) < num_chunks:
            if len(remaining) < self.batch_size:
                if self.shuffle:
                    perm = torch.randperm(len(pool_indices), generator=self.generator).tolist()
                else:
                    perm = list(range(len(pool_indices)))
                remaining = remaining + [pool_indices[j] for j in perm]
            chunk, remaining = (remaining[:self.batch_size], remaining[self.batch_size:])
            chunks.append(chunk)
        return chunks

    def __iter__(self):
        num_chunks = self.num_samples // self.batch_size
        populated_keys = [k for k in self._pool_keys if self._pools[k]]
        if len(populated_keys) == 1:
            chunk_counts = {populated_keys[0]: num_chunks}
        else:
            ratios = self.pool_ratios or {k: len(self._pools[k]) / self.num_samples for k in populated_keys}
            chunk_counts = {}
            remaining_chunks = num_chunks
            for k in populated_keys[:-1]:
                n = max(round(num_chunks * ratios[k]), 1) if num_chunks > 0 else 0
                n = min(n, remaining_chunks)
                chunk_counts[k] = n
                remaining_chunks -= n
            chunk_counts[populated_keys[-1]] = remaining_chunks
        all_chunks = []
        for k in populated_keys:
            all_chunks.extend(self._pool_chunks(self._pools[k], chunk_counts[k]))
        if self.shuffle:
            perm = torch.randperm(len(all_chunks), generator=self.generator).tolist()
        else:
            perm = list(range(len(all_chunks)))
        schedule = [all_chunks[i] for i in perm]
        for chunk in schedule:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        num_chunks = self.num_samples // self.batch_size
        return num_chunks * self.batch_size * self.mini_repeat_count * self.repeat_count

def _phase_probe(label: str, step) -> None:
    import os
    import torch as _torch
    if os.environ.get('VIDEOAUTO_R1_PHASE_PROBE', '0') != '1':
        return
    rank = os.environ.get('RANK', '0')
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = _torch.device(f'cuda:{local_rank}')
    _torch.cuda.synchronize(device)
    alloc = _torch.cuda.memory_allocated(device) / 1000000000.0
    reserved = _torch.cuda.memory_reserved(device) / 1000000000.0
    max_alloc = _torch.cuda.max_memory_allocated(device) / 1000000000.0
    print(f'[RANK {rank}] [STEP {step}] [PHASE: {label}] Alloc: {alloc:.2f}GB | Reserved: {reserved:.2f}GB | MaxAlloc: {max_alloc:.2f}GB', flush=True)
    if _torch.distributed.is_available() and _torch.distributed.is_initialized():
        _torch.distributed.barrier(device_ids=[local_rank])

class _PhaseProbeCallback(TrainerCallback):

    def on_optimizer_step(self, args, state, control, **kwargs):
        _phase_probe('POST_BACKWARD_PRE_OPTIMIZER_STEP', state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        _phase_probe('POST_STEP_SYNC', state.global_step)

class _MemoryCleanupCallback(TrainerCallback):

    def on_step_end(self, args, state, control, **kwargs):
        import gc
        gc.collect()
        torch.cuda.empty_cache()

class _MultimodalTraceWarmupCallback(TrainerCallback):

    def __init__(self, trainer):
        self._trainer = trainer
        self._done = False

    def on_train_begin(self, args, state, control, **kwargs):
        if self._done:
            return
        self._done = True
        rank = os.environ.get('RANK', '0')
        trainer = self._trainer
        video_example = None
        for ex in trainer.train_dataset.list_data_dict:
            if isinstance(ex, dict) and ex.get('problem_type') in ('iou', 'gqa'):
                video_example = ex
                break
        if video_example is None:
            print(f'[RANK {rank}] [VIDEOAUTO_R1_TRACE_WARMUP] no video-bearing (iou/gqa) example found in train_dataset -- skipping warm-up', flush=True)
            return
        print(f'[RANK {rank}] [VIDEOAUTO_R1_TRACE_WARMUP] starting warm-up forward pass (model + ref_model) using a video-bearing example', flush=True)
        device = trainer.accelerator.device
        prev_current_examples = getattr(trainer, '_current_examples', None)
        trainer._current_examples = [video_example]
        try:
            messages = [video_example['messages']]
            prompt_inputs, _audio_mask, _decoded_vision, _prompts_text = trainer._build_omni_prompt_inputs(messages, device)
        finally:
            trainer._current_examples = prev_current_examples
        model_inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in prompt_inputs.items()}
        with torch.no_grad():
            trainer.model(**model_inputs)
            if trainer.ref_model is not None:
                trainer.ref_model(**model_inputs)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        print(f'[RANK {rank}] [VIDEOAUTO_R1_TRACE_WARMUP] warm-up forward pass complete', flush=True)

class OmniGRPOTrainer(Qwen2_5_VL_GRPOVLLMTrainer):

    def _get_train_sampler(self, dataset=None) -> Sampler:
        if dataset is None:
            dataset = self.train_dataset
        return ModalityAwareRepeatSampler(data_source=dataset, mini_repeat_count=self.num_generations, batch_size=self.args.generation_batch_size // self.num_generations, repeat_count=self.num_iterations * self.args.steps_per_generation, shuffle=True, seed=self.args.seed)

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        return ModalityAwareRepeatSampler(data_source=eval_dataset, mini_repeat_count=self.num_generations, seed=self.args.seed)

    def _build_omni_prompt_inputs(self, messages, device):
        tokenizer = self.processing_class.tokenizer
        prompts_text = [tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
        audio_paths = [ex.get('audio_path') if isinstance(ex, dict) else None for ex in self._current_examples]
        audio_sample_mask = [p is not None for p in audio_paths]
        assert len(set(audio_sample_mask)) <= 1, f'ModalityAwareRepeatSampler should guarantee a homogeneous batch (all-audio or all-non-audio), got mixed mask={audio_sample_mask}'
        is_audio_step = any(audio_sample_mask)
        per_item_outs = []
        all_image_inputs = []
        all_video_inputs = []
        all_video_fps = []
        _decode_cache: dict = {}
        for i in range(len(messages)):
            example_key = id(self._current_examples[i]) if i < len(self._current_examples) else None
            cached = _decode_cache.get(example_key) if example_key is not None else None
            if cached is not None:
                image_inputs, video_inputs, video_kwargs, out = cached
            else:
                image_inputs, video_inputs, video_kwargs = cached_process_vision_info([messages[i]], return_video_kwargs=True)
                item_video_kwargs = dict(video_kwargs)
                if item_video_kwargs.get('fps'):
                    item_video_kwargs['fps'] = item_video_kwargs['fps'][0]
                call_kwargs = dict(text=[prompts_text[i]], images=image_inputs, videos=video_inputs, return_tensors='pt', padding=True, padding_side='left', **item_video_kwargs)
                if is_audio_step:
                    call_kwargs['audio'] = [_load_waveform(audio_paths[i])]
                    call_kwargs['use_audio_in_video'] = True
                out = self.processing_class(**call_kwargs)
                if example_key is not None:
                    _decode_cache[example_key] = (image_inputs, video_inputs, video_kwargs, out)
            if image_inputs:
                all_image_inputs.extend(image_inputs)
            if video_inputs:
                all_video_inputs.extend(video_inputs)
                all_video_fps.extend(video_kwargs['fps'])
            per_item_outs.append(out)
        max_len = max((o['input_ids'].size(1) for o in per_item_outs))
        pad_id = self.pad_token_id

        def _pad_ids(t):
            if t.size(1) == max_len:
                return t
            pad = t.new_full((t.size(0), max_len - t.size(1)), pad_id)
            return torch.cat([pad, t], dim=1)

        def _pad_mask(t):
            if t.size(1) == max_len:
                return t
            pad = t.new_zeros((t.size(0), max_len - t.size(1)))
            return torch.cat([pad, t], dim=1)
        prompt_inputs = {'input_ids': torch.cat([_pad_ids(o['input_ids']) for o in per_item_outs], dim=0), 'attention_mask': torch.cat([_pad_mask(o['attention_mask']) for o in per_item_outs], dim=0)}
        if any(('pixel_values' in o for o in per_item_outs)):
            prompt_inputs['pixel_values'] = torch.cat([o['pixel_values'] for o in per_item_outs if 'pixel_values' in o], dim=0)
            prompt_inputs['image_grid_thw'] = torch.cat([o['image_grid_thw'] for o in per_item_outs if 'image_grid_thw' in o], dim=0)
        if any(('pixel_values_videos' in o for o in per_item_outs)):
            prompt_inputs['pixel_values_videos'] = torch.cat([o['pixel_values_videos'] for o in per_item_outs if 'pixel_values_videos' in o], dim=0)
            prompt_inputs['video_grid_thw'] = torch.cat([o['video_grid_thw'] for o in per_item_outs if 'video_grid_thw' in o], dim=0)
            prompt_inputs['video_second_per_grid'] = torch.cat([o['video_second_per_grid'] for o in per_item_outs if 'video_second_per_grid' in o], dim=0)
        if is_audio_step:
            prompt_inputs['input_features'] = torch.cat([o['input_features'] for o in per_item_outs], dim=0)
            prompt_inputs['feature_attention_mask'] = torch.cat([o['feature_attention_mask'] for o in per_item_outs], dim=0)
        for key in list(prompt_inputs.keys()):
            if torch.is_tensor(prompt_inputs[key]):
                prompt_inputs[key] = prompt_inputs[key].to(device)
        decoded_vision = {'image_inputs': all_image_inputs or None, 'video_inputs': all_video_inputs or None, 'video_kwargs': {'fps': all_video_fps}}
        return (prompt_inputs, audio_sample_mask, decoded_vision, prompts_text)

    def _prepare_vllm_inputs(self, messages, prompts_text, image_inputs, video_inputs, video_kwargs):
        vllm_inputs = []
        image_idx = 0
        video_idx = 0
        video_fps_list = video_kwargs['fps']
        audio_paths = [ex.get('audio_path') if isinstance(ex, dict) else None for ex in self._current_examples]
        _waveform_cache: dict = {}
        for sample_i, (message, prompt) in enumerate(zip(messages, prompts_text)):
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
            mm_processor_kwargs = {}
            if audio_paths[sample_i] is not None:
                path = audio_paths[sample_i]
                if path not in _waveform_cache:
                    _waveform_cache[path] = _load_waveform(path)
                waveform = _waveform_cache[path]
                tmp_mm_data['audio'] = [(waveform, float(AUDIO_SAMPLE_RATE))]
                mm_processor_kwargs['use_audio_in_video'] = True
            if tmp_mm_data:
                tmp_llm_inputs['multi_modal_data'] = tmp_mm_data
            if len(tmp_video_fps_list) > 0:
                mm_processor_kwargs['fps'] = tmp_video_fps_list[0]
            if mm_processor_kwargs:
                tmp_llm_inputs['mm_processor_kwargs'] = mm_processor_kwargs
            vllm_inputs.append(tmp_llm_inputs)
        if image_inputs:
            assert image_idx == len(image_inputs)
        if video_inputs:
            assert video_idx == len(video_inputs)
        return vllm_inputs

    def _generate_and_score_completions(self, inputs):
        from vllm import SamplingParams as _RealSP

        def _sp_compat(**kw):
            kw.pop('guided_decoding', None)
            return _RealSP(**kw)
        _orig_sp = _base_mod.SamplingParams
        _base_mod.SamplingParams = _sp_compat
        self._current_examples = inputs
        try:
            return self._generate_and_score_completions_omni(inputs)
        finally:
            _base_mod.SamplingParams = _orig_sp
            self._current_examples = None

    def _generate_and_score_completions_omni(self, inputs):
        import gc
        import os
        import time
        from trl.extras.profiling import profiling_context
        from trl.trainer.utils import pad
        rank0 = os.environ.get('RANK', '0') == '0'
        logger = _base_mod.logger

        def _log_stage(label, t0):
            if rank0:
                logger.info(f'RANK 0 TIMING: {label} took {time.time() - t0:.1f}s')
        device = self.accelerator.device
        mode = 'train' if self.model.training else 'eval'
        solutions = [example['response'] for example in inputs]
        problem_types = [example['problem_type'] for example in inputs]
        messages = [example['messages'] for example in inputs]
        _t0 = time.time()
        prompt_inputs, audio_sample_mask, decoded_vision, prompts_text = self._build_omni_prompt_inputs(messages, device)
        _log_stage('_build_omni_prompt_inputs (per-sample decode + processor calls)', _t0)
        prompt_ids = prompt_inputs['input_ids'].to(device)
        prompt_mask = prompt_inputs['attention_mask'].to(device)
        assert prompt_ids.shape[-1] <= self.max_prompt_length, f'Prompt length {prompt_ids.shape[-1]} exceeds max_prompt_length {self.max_prompt_length}'
        logger.info(f"RANK {os.environ.get('RANK', '0')}: Generating completions for problem types: {problem_types}")
        assert self.use_vllm and self.vllm_mode == 'colocate'
        if self.state.global_step != self._last_loaded_step:
            if os.environ.get('VIDEOAUTO_R1_SKIP_VLLM_SYNC', '0') != '1':
                _t0 = time.time()
                self._move_model_to_vllm()
                _log_stage('_move_model_to_vllm (ZeRO-3 param gather + vLLM weight load)', _t0)
            else:
                print(f"[RANK {os.environ.get('RANK', '0')}] [STEP {self.state.global_step}] VIDEOAUTO_R1_SKIP_VLLM_SYNC=1: skipping _move_model_to_vllm()", flush=True)
            self._last_loaded_step = self.state.global_step
        guided_decoding = None
        base_generation_kwargs = {'n': 1, 'repetition_penalty': self.repetition_penalty, 'temperature': self.temperature, 'top_p': self.top_p, 'top_k': -1 if self.top_k is None else self.top_k, 'min_p': 0.0 if self.min_p is None else self.min_p, 'max_tokens': self.max_completion_length, 'guided_decoding': guided_decoding}
        if self.args.generation_kwargs is not None:
            base_generation_kwargs.update(self.args.generation_kwargs)
        _t0 = time.time()
        vllm_inputs = self._prepare_vllm_inputs(messages, prompts_text, decoded_vision['image_inputs'], decoded_vision['video_inputs'], decoded_vision['video_kwargs'])
        _log_stage('_prepare_vllm_inputs (audio waveform load + multi_modal_data build)', _t0)
        _phase_probe('PRE_ROLLOUT', self.state.global_step)
        if self.vllm_tensor_parallel_size > 1:
            orig_size = len(vllm_inputs)
            gathered_vllm_inputs = [None for _ in range(self.vllm_tensor_parallel_size)]
            torch.distributed.all_gather_object(gathered_vllm_inputs, vllm_inputs, group=self.tp_group)
            all_vllm_inputs = [p for sublist in gathered_vllm_inputs for p in sublist]
            gathered_problem_types = [None for _ in range(self.vllm_tensor_parallel_size)]
            torch.distributed.all_gather_object(gathered_problem_types, problem_types, group=self.tp_group)
            all_problem_types = [p for sublist in gathered_problem_types for p in sublist]
        else:
            all_vllm_inputs = vllm_inputs
            all_problem_types = problem_types
        all_sampling_params = [_base_mod.SamplingParams(**{**base_generation_kwargs, 'max_tokens': min(base_generation_kwargs['max_tokens'], LONG_REASONING_MAX_COMPLETION_TOKENS) if pt in LONG_REASONING_PROBLEM_TYPES else base_generation_kwargs['max_tokens']}) for pt in all_problem_types]
        _t0 = time.time()
        with profiling_context(self, 'vLLM.generate'):
            all_outputs = self.llm.generate(all_vllm_inputs, sampling_params=all_sampling_params, use_tqdm=False)
        _log_stage(f'llm.generate ({len(all_vllm_inputs)} prompts)', _t0)
        if os.environ.get('VIDEOAUTO_R1_PHASE_PROBE', '0') == '1':
            _rank_for_probe = os.environ.get('RANK', '0')
            _completion_summaries = [f'len={len(o.token_ids)},finish={o.finish_reason}' for outputs in all_outputs for o in outputs.outputs]
            print(f'[RANK {_rank_for_probe}] [STEP {self.state.global_step}] COMPLETIONS: problem_types={problem_types} summaries={_completion_summaries}', flush=True)
        completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
        del all_outputs
        gc.collect()
        torch.cuda.empty_cache()
        if self.vllm_tensor_parallel_size > 1:
            local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
            tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
            completion_ids = completion_ids[tp_slice]
        completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
        completion_ids = pad(completion_ids, padding_value=self.pad_token_id)
        prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        completion_lengths = completion_mask.sum(1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        batch_size = self.args.per_device_train_batch_size if mode == 'train' else self.args.per_device_eval_batch_size
        common_kwargs = dict(messages=messages, pixel_values=prompt_inputs.get('pixel_values'), image_grid_thw=prompt_inputs.get('image_grid_thw'), pixel_values_videos=prompt_inputs.get('pixel_values_videos'), video_grid_thw=prompt_inputs.get('video_grid_thw'), video_second_per_grid=prompt_inputs.get('video_second_per_grid'), input_features=prompt_inputs.get('input_features'), feature_attention_mask=prompt_inputs.get('feature_attention_mask'), audio_sample_mask=audio_sample_mask)
        _phase_probe('POST_ROLLOUT_PRE_LOGPS', self.state.global_step)
        with torch.no_grad():
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self.args.gradient_accumulation_steps % generate_every != 0:
                _t0 = time.time()
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size=batch_size, **common_kwargs)
                _log_stage('old_per_token_logps forward pass', _t0)
            else:
                old_per_token_logps = None
            if self.beta != 0.0:
                _t0 = time.time()
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size=batch_size, **common_kwargs)
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size=batch_size, **common_kwargs)
                _log_stage('ref_per_token_logps forward pass', _t0)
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
        output = {'messages': messages, 'prompt_ids': prompt_ids, 'prompt_mask': prompt_mask, 'completion_ids': completion_ids, 'completion_mask': completion_mask, 'advantages': advantages, 'problem_types': problem_types, 'audio_sample_mask': audio_sample_mask}
        if old_per_token_logps is not None:
            output['old_per_token_logps'] = old_per_token_logps
        if ref_per_token_logps is not None:
            output['ref_per_token_logps'] = ref_per_token_logps
        for key in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw', 'video_second_per_grid', 'input_features', 'feature_attention_mask'):
            if prompt_inputs.get(key) is not None:
                output[key] = prompt_inputs[key]
        return output

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False, messages=None, pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None, video_second_per_grid=None, input_features=None, feature_attention_mask=None, audio_sample_mask=None):
        import os
        import time
        from trl.trainer.utils import entropy_from_logits, selective_log_softmax
        _rank = os.environ.get('RANK', '0')
        _logger = _base_mod.logger
        if os.environ.get('VIDEOAUTO_R1_MODULE_TRACE', '0') == '1':
            if not hasattr(self, '_module_trace_hooked_ids'):
                self._module_trace_hooked_ids = set()
            if id(model) not in self._module_trace_hooked_ids:
                self._module_trace_hooked_ids.add(id(model))
                model_label = 'ref_model' if model is getattr(self, 'ref_model', None) else 'model'
                for _mod_name, _mod in model.named_modules():
                    if _mod_name == '':
                        continue

                    def _module_pre_hook(mod, inp, _name=_mod_name, _label=model_label):
                        print(f'[RANK {_rank}] [{_label}] EXECUTING: {_name}', flush=True)
                    _mod.register_forward_pre_hook(_module_pre_hook)
                print(f'[RANK {_rank}] [VIDEOAUTO_R1_MODULE_TRACE=1] Registered forward-pre-hooks on {model_label} ({sum((1 for _ in model.named_modules())) - 1} submodules)', flush=True)
        B = input_ids.size(0)
        batch_size = batch_size or B
        if audio_sample_mask is None:
            audio_sample_mask = [False] * B
        assert len(set(audio_sample_mask)) <= 1, f'ModalityAwareRepeatSampler should guarantee a homogeneous batch (all-audio or all-non-audio), got mixed mask={audio_sample_mask}'
        use_audio_in_video = any(audio_sample_mask)
        all_logps = [None] * B
        all_entropies = [None] * B if compute_entropy else None
        full_batch = {'messages': messages}
        if pixel_values is not None:
            full_batch['pixel_values'] = pixel_values
            full_batch['image_grid_thw'] = image_grid_thw
        if pixel_values_videos is not None:
            full_batch['pixel_values_videos'] = pixel_values_videos
            full_batch['video_grid_thw'] = video_grid_thw
            full_batch['video_second_per_grid'] = video_second_per_grid
        if input_features is not None:
            full_batch['input_features'] = input_features
            full_batch['feature_attention_mask'] = feature_attention_mask
            full_batch['audio_sample_mask'] = audio_sample_mask
        per_sample = _split_visual_data_omni(full_batch)
        for start in range(0, B, batch_size):
            end = min(start + batch_size, B)
            chunk_orig_idx = list(range(start, end))
            chunk_dict = {}
            if 'pixel_values' in per_sample:
                chunk_dict['pixel_values'] = [per_sample['pixel_values'][i] for i in chunk_orig_idx]
                chunk_dict['image_grid_thw'] = [per_sample['image_grid_thw'][i] for i in chunk_orig_idx]
            if 'pixel_values_videos' in per_sample:
                chunk_dict['pixel_values_videos'] = [per_sample['pixel_values_videos'][i] for i in chunk_orig_idx]
                chunk_dict['video_grid_thw'] = [per_sample['video_grid_thw'][i] for i in chunk_orig_idx]
                chunk_dict['video_second_per_grid'] = [per_sample['video_second_per_grid'][i] for i in chunk_orig_idx]
            if use_audio_in_video and 'input_features' in per_sample:
                chunk_dict['input_features'] = [per_sample['input_features'][i] for i in chunk_orig_idx]
                chunk_dict['feature_attention_mask'] = [per_sample['feature_attention_mask'][i] for i in chunk_orig_idx]
            chunk_dict = _unsplit_visual_data_omni(chunk_dict)
            model_inputs = {'input_ids': input_ids[start:end], 'attention_mask': attention_mask[start:end], 'use_audio_in_video': use_audio_in_video, 'logits_to_keep': logits_to_keep + 1}
            for key in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw', 'video_second_per_grid', 'input_features', 'feature_attention_mask'):
                if key in chunk_dict:
                    model_inputs[key] = chunk_dict[key]
            _vgt = model_inputs.get('video_grid_thw')
            _vgt_desc = [list(map(int, row)) for row in _vgt] if _vgt is not None else None
            _now = time.strftime('%Y-%m-%d %H:%M:%S')
            print(f"{_now} RANK {_rank} CHUNK START: samples {chunk_orig_idx}, seq_len={model_inputs['input_ids'].shape[-1]}, video_grid_thw={_vgt_desc}, use_audio_in_video={use_audio_in_video}", flush=True)
            _chunk_t0 = time.time()
            logits = model(**model_inputs).logits
            _chunk_dt = time.time() - _chunk_t0
            _now = time.strftime('%Y-%m-%d %H:%M:%S')
            print(f"{_now} RANK {_rank} CHUNK TIMING: forward pass for samples {chunk_orig_idx} took {_chunk_dt:.1f}s, seq_len={model_inputs['input_ids'].shape[-1]}, video_grid_thw={_vgt_desc}, use_audio_in_video={use_audio_in_video}", flush=True)
            logits = logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :]
            logits = logits / self.temperature
            chunk_completion_ids = model_inputs['input_ids'][:, -logits_to_keep:]
            logps = selective_log_softmax(logits, chunk_completion_ids)
            if compute_entropy:
                with torch.no_grad():
                    entropies = entropy_from_logits(logits)
            for row, orig_i in enumerate(chunk_orig_idx):
                all_logps[orig_i] = logps[row]
                if compute_entropy:
                    all_entropies[orig_i] = entropies[row]
        logps = torch.stack(all_logps, dim=0)
        entropies = torch.stack(all_entropies, dim=0) if compute_entropy else None
        return (logps, entropies)

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError('The GRPOTrainer does not support returning outputs')
        import os
        prompt_ids, prompt_mask = (inputs['prompt_ids'], inputs['prompt_mask'])
        completion_ids, completion_mask = (inputs['completion_ids'], inputs['completion_mask'])
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        _base_mod.logger.info(f"RANK {os.environ.get('RANK', '0')}: Starting PyTorch backward pass for problem types: {inputs.get('problem_types', 'Unknown')}")
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep, compute_entropy=self.top_entropy_quantile < 1.0, messages=inputs.get('messages'), pixel_values=inputs.get('pixel_values'), image_grid_thw=inputs.get('image_grid_thw'), pixel_values_videos=inputs.get('pixel_values_videos'), video_grid_thw=inputs.get('video_grid_thw'), video_second_per_grid=inputs.get('video_second_per_grid'), input_features=inputs.get('input_features'), feature_attention_mask=inputs.get('feature_attention_mask'), audio_sample_mask=inputs.get('audio_sample_mask'))
        if self.top_entropy_quantile < 1.0:
            entropy_mask = _base_mod.get_high_entropy_mask(entropies, completion_mask, 1 - self.top_entropy_quantile)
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
        self._metrics[mode]['clip_ratio/low_min'].append(_base_mod.nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]['clip_ratio/high_mean'].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]['clip_ratio/high_max'].append(_base_mod.nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]['clip_ratio/region_mean'].append(gathered_clip_ratio.nanmean().item())
        return loss

    @profiling_decorator
    def _move_model_to_vllm(self):
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed
            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext
        weight_updates = []
        for name, param in self.model.named_parameters():
            name = self._fix_param_name_to_vllm(name)
            if name == 'model' or name.startswith('model.') or name == 'lm_head' or name.startswith('lm_head.'):
                name = 'language_model.' + name
            with gather_if_zero3([param]):
                weight_updates.append((name, param.data.clone()))
        assert self.vllm_mode == 'colocate'
        self.llm.apply_model(lambda model: model.load_weights(weight_updates))
        self.llm.reset_prefix_cache()
