"""
TPM-DPO trainer (Token-level Prefix Monotonicity for DPO).

Hierarchical adaptive KL penalty with sentence-level scheduling
and token-level prefix monotonicity refinement.
"""

from __future__ import annotations

from typing import Callable, Literal, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    BaseImageProcessor,
    DataCollator,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import EvalLoopOutput
from trl import DPOTrainer

from config import TPMDPOConfig
from models.scheduler import (
    SentenceScheduler,
    compute_sample_reward,
    scores_to_beta,
    train_scheduler_step,
)

# For wandb logging
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class TPMDPOTrainer(DPOTrainer):
    """
    TPM-DPO: Token-level Prefix Monotonicity for DPO.

    Workflow per training step:
    1. Forward theta_{t-1} -> features, margin, logp, reward
    2. Train scheduler (delayed, using round t-1 data)
    3. Scheduler predict -> scores -> beta_i per sentence
    4. Token-level adjust: beta_{i,t} in {beta_i^-, beta_i, beta_i^+}
    5. Train policy with weighted DPO loss
    6. Cache for next round
    """

    def __init__(
        self,
        model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
        ref_model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
        args: Optional[TPMDPOConfig] = None,
        data_collator: Optional[DataCollator] = None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        processing_class: Optional[
            Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin]
        ] = None,
        model_init: Optional[Callable[[], PreTrainedModel]] = None,
        compute_metrics: Optional[Callable[[EvalLoopOutput], dict]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        peft_config: Optional[dict] = None,
        # Scheduler parameters
        scheduler_hidden_dim: int = 512,
        scheduler_num_layers: int = 4,
        scheduler_lambda: float = 0.1,  # lambda for exploration bonus
        scheduler_lr: float = 1e-4,
        beta_mapping: str = "sigmoid",  # "sigmoid" or "softmax"
    ):
        assert isinstance(args, TPMDPOConfig), "Requires TPMDPOConfig"
        super().__init__(
            model=model,
            ref_model=ref_model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            peft_config=peft_config,
        )

        self.epsilon = args.epsilon
        self.beta_mapping = beta_mapping

        # beta range from perturbation parameter epsilon
        self.beta_minus = self.beta / (1 + self.epsilon)  # min beta
        self.beta_plus = self.beta / (1 - self.epsilon)  # max beta

        # Initialize sentence-level scheduler
        # Input dim = 4 features: margin, logp, reward, seq_len
        # For multi-GPU: get device from accelerator if available, else from model
        if hasattr(self, 'accelerator') and self.accelerator is not None:
            scheduler_device = self.accelerator.device
        else:
            scheduler_device = self.model.device

        self.scheduler = SentenceScheduler(
            input_dim=4,
            hidden_dim=scheduler_hidden_dim,
            num_layers=scheduler_num_layers,
            lambda_explore=scheduler_lambda,
        ).to(scheduler_device)

        self.scheduler_optimizer = torch.optim.Adam(self.scheduler.parameters(), lr=scheduler_lr)

        # Store scheduler params for potential reinitialization in multi-GPU
        self._scheduler_hidden_dim = scheduler_hidden_dim
        self._scheduler_num_layers = scheduler_num_layers
        self._scheduler_lambda = scheduler_lambda
        self._scheduler_lr = scheduler_lr

        # Cache for delayed scheduler training
        self.scheduler_cache = None

        # Step counter for logging
        self._custom_step = 0

        print("TPMDPOTrainer initialized:")
        print(f"  beta = {self.beta}")
        print(f"  epsilon = {self.epsilon}")
        print(f"  beta^- = {self.beta_minus:.6f}")
        print(f"  beta^+ = {self.beta_plus:.6f}")
        print(
            f"  Scheduler: hidden={scheduler_hidden_dim}, layers={scheduler_num_layers}, lambda={scheduler_lambda}"
        )
        print(f"  beta mapping: {beta_mapping}")

    def _forward_pass(self, model: nn.Module, batch: dict) -> dict:
        """
        Forward pass to get per-token log probs and logits.

        Returns dict with:
        - chosen_logps, rejected_logps: sentence-level [batch]
        - chosen_per_token, rejected_per_token: token-level [batch, seq]
        - chosen_mask, rejected_mask: valid token masks [batch, seq]
        - logits, labels, loss_mask: for perturbed computation
        """
        num_examples = batch["prompt_input_ids"].shape[0]
        concat_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)

        # Build input tensors
        prompt_ids = concat_batch["prompt_input_ids"]
        prompt_mask = concat_batch["prompt_attention_mask"]
        comp_ids = concat_batch["completion_input_ids"]
        comp_mask = concat_batch["completion_attention_mask"]

        input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, comp_mask], dim=1)
        loss_mask = torch.cat([torch.zeros_like(prompt_mask), comp_mask], dim=1)

        # Flush left to reduce memory
        for i in range(attention_mask.size(0)):
            first_one = torch.nonzero(attention_mask[i])
            if len(first_one) > 0:
                first_one = first_one[0].item()
                input_ids[i] = torch.roll(input_ids[i], -first_one)
                attention_mask[i] = torch.roll(attention_mask[i], -first_one)
                loss_mask[i] = torch.roll(loss_mask[i], -first_one)

        # Trim empty columns
        empty_cols = attention_mask.sum(dim=0) == 0
        if empty_cols.any():
            first_empty = torch.nonzero(empty_cols)
            if len(first_empty) > 0:
                first_empty = first_empty[0].item()
                input_ids = input_ids[:, :first_empty]
                attention_mask = attention_mask[:, :first_empty]
                loss_mask = loss_mask[:, :first_empty]

        # Apply max_length
        if self.args.max_length:
            input_ids = input_ids[:, : self.args.max_length]
            attention_mask = attention_mask[:, : self.args.max_length]
            loss_mask = loss_mask[:, : self.args.max_length]

        # Forward
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        # Shift for next-token prediction
        labels = torch.roll(input_ids, -1, dims=1)
        loss_mask = torch.roll(loss_mask, -1, dims=1).bool()

        # Align shapes
        if logits.shape[1] != labels.shape[1]:
            seq_len = labels.shape[1]
            logits = logits[:, -seq_len:]

        # Per-token log probs
        labels_safe = labels.clone()
        labels_safe[~loss_mask] = 0
        per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels_safe.unsqueeze(2)).squeeze(2)
        per_token_logps[~loss_mask] = 0

        # Sentence-level log probs
        all_logps = per_token_logps.sum(dim=1)

        return {
            "chosen_logps": all_logps[:num_examples],
            "rejected_logps": all_logps[num_examples:],
            "chosen_per_token": per_token_logps[:num_examples],
            "rejected_per_token": per_token_logps[num_examples:],
            "chosen_mask": loss_mask[:num_examples],
            "rejected_mask": loss_mask[num_examples:],
            "logits": logits,
            "labels": labels_safe,
            "loss_mask": loss_mask,
        }

    def _compute_features(self, policy: dict, ref: dict) -> torch.Tensor:
        """
        Compute per-sample features for scheduler.

        Features: [margin, logp, reward, seq_len]
        Min-max normalization for each feature.
        """
        margin = (policy["chosen_logps"] - ref["chosen_logps"]) - (policy["rejected_logps"] - ref["rejected_logps"])
        logp = policy["chosen_logps"]
        logp_normalized = torch.sigmoid(logp / 10.0)
        reward = margin
        valid_mask = policy["chosen_mask"] | policy["rejected_mask"]
        seq_lens = valid_mask.sum(dim=1).float()
        seq_lens_normalized = seq_lens / seq_lens.max().clamp(min=1)

        def min_max_normalization(x):
            min_val = x.min()
            max_val = x.max()
            if (max_val - min_val) < 1e-8:
                return torch.zeros_like(x)
            return (x - min_val) / (max_val - min_val)

        features = torch.stack(
            [
                min_max_normalization(margin),
                min_max_normalization(logp_normalized),
                min_max_normalization(reward),
                min_max_normalization(seq_lens_normalized),
            ],
            dim=1,
        )
        return features

    def _compute_token_beta(self, policy: dict, ref: dict, beta_i: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Compute per-token beta_{i,t} via prefix monotonicity test.

        For each sentence i with beta_i:
        - beta_i^- = beta_i / (1 + epsilon)
        - beta_i^+ = beta_i / (1 - epsilon)
        - Test monotonicity at each token -> select beta_{i,t}

        Args:
            policy: policy outputs
            ref: reference outputs
            beta_i: [batch] per-sentence beta from scheduler

        Returns:
            beta_t: [batch, seq] per-token beta
            info: dict with intermediate values
        """
        # Token-level policy gaps
        delta_theta = policy["chosen_per_token"] - policy["rejected_per_token"]
        delta_ref = ref["chosen_per_token"] - ref["rejected_per_token"]

        # Token separation: Delta_theta(t) - Delta_ref(t)
        token_sep = delta_theta - delta_ref  # [batch, seq]

        # Prefix separation s_t = cumsum
        s_t = torch.cumsum(token_sep, dim=1)  # [batch, seq]

        # Perturbed log-probs via logit mixing (memory-optimized)
        labels = policy["labels"]  # [2*batch, seq]
        loss_mask = policy["loss_mask"]
        num_examples = policy["chosen_per_token"].size(0)

        # Perturbed logits for beta^- (decreasing case)
        # Compute in-place and free immediately
        logits_minus = (1 + self.epsilon) * policy["logits"] - self.epsilon * ref["logits"]
        per_token_minus = torch.gather(logits_minus.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        del logits_minus
        per_token_minus[~loss_mask] = 0

        # Perturbed logits for beta^+ (increasing case)
        logits_plus = (1 - self.epsilon) * policy["logits"] + self.epsilon * ref["logits"]
        per_token_plus = torch.gather(logits_plus.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        del logits_plus
        per_token_plus[~loss_mask] = 0

        # Free original logits - no longer needed
        del policy["logits"], ref["logits"]
        torch.cuda.empty_cache()

        # Split into chosen/rejected
        minus_chosen = per_token_minus[:num_examples]
        minus_rejected = per_token_minus[num_examples:]
        plus_chosen = per_token_plus[:num_examples]
        plus_rejected = per_token_plus[num_examples:]

        # Perturbed policy gaps
        delta_minus = minus_chosen - minus_rejected
        delta_plus = plus_chosen - plus_rejected

        # Perturbed prefix separations
        s_minus = torch.cumsum(delta_minus - delta_ref, dim=1)
        s_plus = torch.cumsum(delta_plus - delta_ref, dim=1)

        # Monotonicity test
        decreasing = (s_minus > s_t) & (s_t > s_plus)
        increasing = (s_minus < s_t) & (s_t < s_plus)

        # Per-sentence beta bounds
        beta_i_minus = beta_i / (1 + self.epsilon)  # [batch]
        beta_i_plus = beta_i / (1 - self.epsilon)  # [batch]

        # Expand to token level and apply token-level adjustments
        batch_size, seq_len = s_t.shape
        beta_t = beta_i.unsqueeze(1).expand(batch_size, seq_len).clone()
        beta_t = torch.where(decreasing, beta_i_minus.unsqueeze(1).expand_as(beta_t), beta_t)
        beta_t = torch.where(increasing, beta_i_plus.unsqueeze(1).expand_as(beta_t), beta_t)

        # Valid mask
        valid_mask = policy["chosen_mask"] | policy["rejected_mask"]

        # Token steps for metrics
        token_steps = decreasing.float() - increasing.float()

        info = {
            "token_separation": token_sep,
            "valid_mask": valid_mask,
            "token_steps": token_steps,
            "s_t": s_t,
            "s_minus": s_minus,
            "s_plus": s_plus,
            "beta_i_minus": beta_i_minus,
            "beta_i_plus": beta_i_plus,
            "decreasing": decreasing,
            "increasing": increasing,
        }

        return beta_t, info

    def _log_to_wandb(self, metrics: dict, step: int):
        """Log detailed metrics to wandb."""
        if not WANDB_AVAILABLE or wandb.run is None:
            return

        # Create organized log dict
        log_dict = {}

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                log_dict[key] = value
            elif isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    log_dict[key] = value.item()

        wandb.log(log_dict, step=step)

    def get_batch_loss_metrics(
        self,
        model,
        batch: dict[str, Union[list, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        """Compute loss with per-sentence beta_i and per-token beta_{i,t}."""
        metrics = {}
        prefix = "eval_" if train_eval == "eval" else ""

        # ==========================================
        # STEP 1: Forward passes
        # ==========================================
        with torch.no_grad():
            ref_outputs = self._forward_pass(self.ref_model or self.model, batch)

        torch.cuda.empty_cache()
        policy_outputs = self._forward_pass(model, batch)
        torch.cuda.empty_cache()

        # ==========================================
        # STEP 2: Train scheduler (delayed)
        # ==========================================
        scheduler_trained = False
        if train_eval == "train" and self.scheduler_cache is not None:
            cached = self.scheduler_cache
            scheduler_metrics = train_scheduler_step(
                self.scheduler,
                self.scheduler_optimizer,
                cached["features"],
                cached["rewards"],
                cached["exploit_scores"],
            )
            metrics["scheduler/loss_exploit"] = scheduler_metrics["loss_exploit"]
            metrics["scheduler/loss_explore"] = scheduler_metrics["loss_explore"]
            metrics["scheduler/loss_total"] = scheduler_metrics["loss_total"]
            scheduler_trained = True

        # ==========================================
        # STEP 3: Scheduler predict -> beta_i
        # ==========================================
        features = self._compute_features(policy_outputs, ref_outputs)

        with torch.no_grad():
            scores, exploit_scores, h = self.scheduler(features)
            explore_scores = self.scheduler.get_explore_scores(h)

        beta_i = scores_to_beta(scores, self.beta_minus, self.beta_plus, method=self.beta_mapping)

        # ==========================================
        # STEP 4: Token-level beta_{i,t}
        # ==========================================
        beta_t, token_info = self._compute_token_beta(policy_outputs, ref_outputs, beta_i)

        # ==========================================
        # STEP 5: Compute loss
        # ==========================================
        token_sep = token_info["token_separation"]
        valid_mask = token_info["valid_mask"]

        # Weighted DPO logits
        weighted_logits = (beta_t * token_sep * valid_mask).sum(dim=1)

        # DPO loss
        losses = -F.logsigmoid(weighted_logits)

        # ==========================================
        # STEP 6: Cache for next round
        # ==========================================
        if train_eval == "train":
            # Compute sample-level rewards for scheduler training
            margin = (policy_outputs["chosen_logps"] - ref_outputs["chosen_logps"]) - (
                policy_outputs["rejected_logps"] - ref_outputs["rejected_logps"]
            )
            # p_i = sigmoid(log pi(y^w|x)/tau), tau=10 (paper Eq. reward)
            logp = torch.sigmoid(policy_outputs["chosen_logps"] / 10.0)
            reward = margin  # use margin as reward proxy

            sample_rewards = compute_sample_reward(margin, logp, reward)

            self.scheduler_cache = {
                "features": features.detach(),
                "rewards": sample_rewards.detach(),
                "exploit_scores": exploit_scores.detach(),
                "margin": margin.detach(),
                "logp": logp.detach(),
            }

        # ==========================================
        # Detailed Metrics for Monitoring
        # ==========================================
        n_valid = valid_mask.sum()

        # Basic DPO metrics
        avg_beta = (beta_t * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)

        chosen_rewards = avg_beta * (policy_outputs["chosen_logps"] - ref_outputs["chosen_logps"]).detach()
        rejected_rewards = avg_beta * (policy_outputs["rejected_logps"] - ref_outputs["rejected_logps"]).detach()

        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().item()
        metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().item()
        metrics[f"{prefix}rewards/accuracies"] = reward_accuracies.mean().item()
        metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().item()
        metrics[f"{prefix}logps/chosen"] = policy_outputs["chosen_logps"].mean().item()
        metrics[f"{prefix}logps/rejected"] = policy_outputs["rejected_logps"].mean().item()

        # ==========================================
        # WANDB-ONLY LOGGING
        # ==========================================
        if train_eval == "train" and WANDB_AVAILABLE and wandb.run is not None:
            token_steps = token_info["token_steps"]

            # Token-level metrics
            n_decreasing = float(((token_steps == 1) & valid_mask).sum().item())
            n_increasing = float(((token_steps == -1) & valid_mask).sum().item())
            n_neutral = float(((token_steps == 0) & valid_mask).sum().item())
            n_total = float(n_valid.item())

            beta_t_valid = beta_t[valid_mask]

            wandb_metrics = {
                # Token-level
                "token_beta/n_decreasing": n_decreasing,
                "token_beta/n_increasing": n_increasing,
                "token_beta/n_neutral": n_neutral,
                "token_beta/ratio_decreasing": n_decreasing / n_total if n_total > 0 else 0.0,
                "token_beta/ratio_increasing": n_increasing / n_total if n_total > 0 else 0.0,
                "token_beta/ratio_neutral": n_neutral / n_total if n_total > 0 else 0.0,
                "token_beta/mean": beta_t_valid.mean().item(),
                "token_beta/std": beta_t_valid.std().item(),
                "token_beta/min": beta_t_valid.min().item(),
                "token_beta/max": beta_t_valid.max().item(),
                # Scheduler
                "scheduler/score_mean": scores.mean().item(),
                "scheduler/score_std": scores.std().item(),
                "scheduler/exploit_score_mean": exploit_scores.mean().item(),
                "scheduler/explore_score_mean": explore_scores.mean().item(),
            }

            # Add scheduler losses if available
            if "scheduler/loss_exploit" in metrics:
                wandb_metrics["scheduler/loss_exploit"] = metrics["scheduler/loss_exploit"]
                wandb_metrics["scheduler/loss_explore"] = metrics["scheduler/loss_explore"]
                wandb_metrics["scheduler/loss_total"] = metrics["scheduler/loss_total"]

            # Reward signal
            if self.scheduler_cache is not None:
                cached_rewards = self.scheduler_cache["rewards"]
                cached_margin = self.scheduler_cache["margin"]
                wandb_metrics["reward_signal/sample_reward_mean"] = cached_rewards.mean().item()
                wandb_metrics["reward_signal/margin_mean"] = cached_margin.mean().item()

            # Correlation
            if scheduler_trained and self.scheduler_cache is not None:
                try:
                    with torch.no_grad():
                        pred_scores, _, _ = self.scheduler(self.scheduler_cache["features"])
                    correlation = torch.corrcoef(
                        torch.stack([pred_scores, self.scheduler_cache["rewards"]])
                    )[0, 1]
                    if not torch.isnan(correlation):
                        wandb_metrics["scheduler/reward_correlation"] = correlation.item()
                except Exception:
                    pass

            # Prefix separation
            s_t = token_info["s_t"]
            s_minus = token_info["s_minus"]
            s_plus = token_info["s_plus"]
            gap = (s_minus - s_plus).abs()
            wandb_metrics["prefix_sep/gap_mean"] = gap[valid_mask].mean().item()
            wandb_metrics["prefix_sep/s_t_mean"] = s_t[valid_mask].mean().item()
            wandb_metrics["prefix_sep/s_t_std"] = s_t[valid_mask].std().item()

            # Log to wandb
            self._custom_step += 1
            wandb.log(wandb_metrics, step=self._custom_step)

        return losses.mean(), metrics
