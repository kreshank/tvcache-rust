"""Minimal GRPO trainer for live cache validation: vLLM rollouts + LoRA policy updates on one GPU.

Each step: the environment runs batch x group rollouts concurrently (tool calls go through the
live TVCache server), rewards are normalized within each group (GRPO), and one optimizer step is
taken on the LoRA weights with a token-level policy-gradient loss over the model's own tokens.
The updated adapter is saved and loaded into vLLM for the next step, so the policy that generates
rollouts is always the one being trained (on-policy, one update per step).

Sequences are kept as token ids end to end (vLLM is fed token ids, observations are appended as
tokens), so the training forward pass sees exactly the tokens the sampler saw.
"""
import asyncio
import math
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Rollout:
    """A finished rollout: token ids after the prompt are a mix of model and observation tokens."""
    prompt_ids: list
    ids: list = field(default_factory=list)       # full sequence (prompt + response)
    mask: list = field(default_factory=list)      # 1 for model-generated tokens (trained on)
    reward: float = 0.0
    group: object = None                          # GRPO group key (task)
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.ids:
            self.ids = list(self.prompt_ids)
            self.mask = [0] * len(self.prompt_ids)

    def add(self, tokens, generated):
        self.ids.extend(tokens)
        self.mask.extend([1 if generated else 0] * len(tokens))

    @property
    def response_tokens(self):
        return len(self.ids) - len(self.prompt_ids)


def group_advantages(rollouts, eps=1e-6):
    """GRPO: (r - mean) / (std + eps) within each group; zero when a group has no variance."""
    groups = {}
    for r in rollouts:
        groups.setdefault(r.group, []).append(r)
    adv = {}
    for members in groups.values():
        rewards = [m.reward for m in members]
        mean = sum(rewards) / len(rewards)
        std = math.sqrt(sum((x - mean) ** 2 for x in rewards) / max(1, len(rewards) - 1))
        for m in members:
            adv[id(m)] = (m.reward - mean) / (std + eps) if std > 0 else 0.0
    return [adv[id(r)] for r in rollouts]


def train_device_index(device):
    return int(device.split(":")[1])


class Trainer:
    def __init__(self, model, out_dir, *, lora_rank=32, lora_alpha=64, lr=3e-5, max_model_len=16384,
                 gpu_memory_utilization=0.35, max_num_seqs=64, grad_clip=1.0, micro_tokens=16384,
                 train_device=0):
        self.model_path, self.out = str(model), Path(out_dir)
        self.lora_rank, self.lora_alpha, self.lr = lora_rank, lora_alpha, lr
        self.max_model_len, self.gpu_mem, self.max_num_seqs = max_model_len, gpu_memory_utilization, max_num_seqs
        self.grad_clip, self.micro_tokens = grad_clip, micro_tokens
        self.version = 0
        # vLLM samples on the first visible GPU; training can use another (2-GPU runs).
        self.train_device = f"cuda:{train_device}"
        self.engine = self.tokenizer = self.policy = self.optimizer = None

    # ---------------------------------------------------------------- setup
    async def start(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        from vllm import AsyncEngineArgs
        from vllm import AsyncLLMEngine as Engine

        self.engine = Engine.from_engine_args(AsyncEngineArgs(
            model=self.model_path, dtype="bfloat16", max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_mem, max_num_seqs=self.max_num_seqs, enable_prefix_caching=True,
            enable_lora=True, max_lora_rank=self.lora_rank, max_loras=2, seed=0, disable_log_stats=True,
        ))
        tokenizer = self.engine.get_tokenizer()
        self.tokenizer = await tokenizer if asyncio.iscoroutine(tokenizer) else tokenizer
        base = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=torch.bfloat16, device_map={"": train_device_index(self.train_device)},
                                                    attn_implementation="sdpa")
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        base.config.use_cache = False
        self.policy = get_peft_model(base, LoraConfig(
            r=self.lora_rank, lora_alpha=self.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        self.policy.enable_input_require_grads()
        params = [p for p in self.policy.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.save_adapter()  # version 1 == base model (LoRA B is zero-initialized)

    def save_adapter(self):
        self.version += 1
        path = self.out / "adapters" / f"v{self.version:04d}"
        self.policy.save_pretrained(str(path))
        self.adapter_path = path
        return path

    def lora_request(self):
        from vllm.lora.request import LoRARequest
        return LoRARequest(f"policy-v{self.version}", self.version, str(self.adapter_path))

    # ---------------------------------------------------------------- sampling
    async def generate(self, ids, params, request_id):
        final = None
        async for final in self.engine.generate({"prompt_token_ids": ids}, params, request_id,
                                                lora_request=self.lora_request()):
            pass
        return final.outputs[0]

    # ---------------------------------------------------------------- update
    def train_step(self, rollouts):
        """One optimizer step on the batch. Returns training metrics."""
        import torch

        started = time.monotonic()
        advantages = group_advantages(rollouts)
        work = [(r, a) for r, a in zip(rollouts, advantages) if a != 0.0 and sum(r.mask) > 0]
        total_tokens = sum(sum(r.mask) for r, _ in work)
        metrics = dict(rollouts=len(rollouts), trained_rollouts=len(work), trained_tokens=total_tokens)
        if not work:
            metrics.update(loss=0.0, grad_norm=0.0, train_s=time.monotonic() - started, skipped=True)
            return metrics
        self.policy.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum, logp_sum = 0.0, 0.0
        for rollout, advantage in work:
            ids = torch.tensor(rollout.ids[:self.max_model_len], device=self.train_device).unsqueeze(0)
            mask = torch.tensor(rollout.mask[1:ids.shape[1]], device=self.train_device, dtype=torch.float32)
            logits = self.policy(input_ids=ids).logits[0, :-1].float()
            logp = torch.log_softmax(logits, dim=-1).gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
            del logits
            # ratio == 1 at the on-policy point, so this is the PPO/GRPO gradient for one update
            ratio = torch.exp(logp - logp.detach())
            loss = -(advantage * ratio * mask).sum() / total_tokens
            loss.backward()
            loss_sum += loss.item()
            logp_sum += (logp.detach() * mask).sum().item()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.policy.parameters() if p.requires_grad], self.grad_clip).item()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.device(self.train_device):
            torch.cuda.empty_cache()
        self.save_adapter()
        metrics.update(loss=loss_sum, grad_norm=grad_norm, mean_token_logp=logp_sum / total_tokens,
                       train_s=time.monotonic() - started, adapter_version=self.version)
        return metrics
