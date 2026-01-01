# Copyright © 2024 Apple Inc.
# WeDLM Entropy-Based Sampler

"""
Entropy-based position selection sampler for WeDLM.

WeDLM uses an entropy-based selection strategy to decide which mask
positions to fill in each decoding step. Lower entropy positions
(more confident predictions) are filled first, with a position penalty
to encourage left-to-right decoding when confidences are similar.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import mlx.core as mx


@dataclass
class SamplingParams:
    """Parameters for WeDLM sampling."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    entropy_threshold: Optional[float] = None
    pos_penalty_factor: float = 0.1
    min_tokens_per_step: int = 1
    max_tokens_per_step: Optional[int] = None
    diversity_aware: bool = True  # Only fill positions with unique predictions


class WeDLMSampler:
    """
    Entropy-based sampler for WeDLM diffusion decoding.

    The sampler computes entropy for each mask position and selects
    positions to fill based on confidence (low entropy = high confidence).
    """

    def __init__(self, params: Optional[SamplingParams] = None):
        self.params = params or SamplingParams()

    def compute_entropy(self, logits: mx.array) -> mx.array:
        """
        Compute entropy for each position from RAW logits.

        Entropy = -sum(p * log(p)) where p is the probability distribution.
        Lower entropy means more confident/peaked distribution.

        NOTE: Entropy is computed from RAW logits, NOT temperature-scaled.
        Temperature is only used for sampling, not for position selection.

        Args:
            logits: Raw logits of shape [..., vocab_size]

        Returns:
            Entropy values of shape [...]
        """
        # Compute probabilities from RAW logits (no temperature scaling!)
        probs = mx.softmax(logits, axis=-1)

        # Compute log probabilities (add small epsilon for numerical stability)
        log_probs = mx.log(probs + 1e-10)

        # Entropy = -sum(p * log(p))
        entropy = -mx.sum(probs * log_probs, axis=-1)

        return entropy

    def apply_top_k(self, logits: mx.array, k: int) -> mx.array:
        """Apply top-k filtering to logits."""
        if k <= 0 or k >= logits.shape[-1]:
            return logits

        # Get top-k values and indices
        top_values = mx.topk(logits, k, axis=-1)
        threshold = top_values[..., -1:]

        # Mask out values below threshold
        mask = logits < threshold
        return mx.where(mask, mx.array(float("-inf")), logits)

    def apply_top_p(self, logits: mx.array, p: float) -> mx.array:
        """Apply nucleus (top-p) filtering to logits."""
        if p >= 1.0:
            return logits

        # Sort logits in descending order
        sorted_indices = mx.argsort(-logits, axis=-1)
        sorted_logits = mx.take_along_axis(logits, sorted_indices, axis=-1)

        # Compute cumulative probabilities
        sorted_probs = mx.softmax(sorted_logits, axis=-1)
        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)

        # Find cutoff
        cutoff_mask = cumulative_probs > p
        # Shift right to keep first token above threshold
        cutoff_mask = mx.concatenate(
            [mx.zeros_like(cutoff_mask[..., :1]), cutoff_mask[..., :-1]], axis=-1
        )

        # Set filtered tokens to -inf
        sorted_logits = mx.where(cutoff_mask, mx.array(float("-inf")), sorted_logits)

        # Unsort
        unsort_indices = mx.argsort(sorted_indices, axis=-1)
        return mx.take_along_axis(sorted_logits, unsort_indices, axis=-1)

    def sample_token(self, logits: mx.array) -> mx.array:
        """
        Sample a token from logits.

        Args:
            logits: Logits of shape [..., vocab_size]

        Returns:
            Sampled token IDs of shape [...]
        """
        # Temperature=0 means greedy decoding
        if self.params.temperature == 0:
            return mx.argmax(logits, axis=-1)

        # Apply temperature
        if self.params.temperature != 1.0:
            logits = logits / self.params.temperature

        # Apply top-k
        if self.params.top_k > 0:
            logits = self.apply_top_k(logits, self.params.top_k)

        # Apply top-p
        if self.params.top_p < 1.0:
            logits = self.apply_top_p(logits, self.params.top_p)

        # Sample
        probs = mx.softmax(logits, axis=-1)
        return mx.random.categorical(mx.log(probs + 1e-10), axis=-1)

    def select_positions_to_fill(
        self,
        entropy: mx.array,
        mask_positions: List[int],
        window_offset: int = 0,
    ) -> Tuple[List[int], mx.array]:
        """
        Select which mask positions to fill based on adjusted entropy.

        Args:
            entropy: Entropy values for mask positions [num_mask_positions]
            mask_positions: Logical indices of mask positions in window
            window_offset: Offset for position penalty calculation

        Returns:
            Tuple of:
            - selected_positions: List of mask position indices to fill
            - adjusted_entropy: Adjusted entropy values
        """
        if len(mask_positions) == 0:
            return [], entropy

        num_positions = len(mask_positions)

        # Compute position penalty (encourages left-to-right decoding)
        base_pos = mask_positions[0]
        distances = mx.array([pos - base_pos for pos in mask_positions], dtype=mx.float32)
        position_penalty = distances * self.params.pos_penalty_factor

        # Adjust entropy with position penalty
        adjusted_entropy = entropy + position_penalty

        # Select positions based on threshold or minimum
        selected_indices = []

        if self.params.entropy_threshold is not None:
            # Select all positions below threshold
            threshold = self.params.entropy_threshold
            for i in range(num_positions):
                if float(adjusted_entropy[i].item()) < threshold:
                    selected_indices.append(i)

        # Ensure at least min_tokens_per_step are selected
        if len(selected_indices) < self.params.min_tokens_per_step:
            # Select the min_tokens_per_step positions with lowest adjusted entropy
            sorted_indices = mx.argsort(adjusted_entropy)
            n_select = min(self.params.min_tokens_per_step, num_positions)
            selected_indices = [int(sorted_indices[i].item()) for i in range(n_select)]

        # Apply max_tokens_per_step limit
        if self.params.max_tokens_per_step is not None:
            selected_indices = selected_indices[: self.params.max_tokens_per_step]

        # Convert to mask positions
        selected_positions = [mask_positions[i] for i in selected_indices]

        return selected_positions, adjusted_entropy

    def select_diverse_positions(
        self,
        logits: mx.array,
        entropy: mx.array,
        mask_positions: List[int],
    ) -> Tuple[List[int], List[int]]:
        """
        Select positions that predict UNIQUE tokens to avoid repetition.

        When multiple mask positions all predict the same token (e.g., "Paris"),
        only select the one with lowest entropy. This prevents filling multiple
        positions with duplicate predictions.

        Args:
            logits: Logits for mask positions [num_mask_positions, vocab_size]
            entropy: Entropy values for mask positions [num_mask_positions]
            mask_positions: Logical indices of mask positions in window

        Returns:
            Tuple of:
            - selected_positions: Logical window indices to fill (with unique predictions)
            - selected_indices: Indices into mask_positions array
        """
        num_positions = len(mask_positions)
        if num_positions == 0:
            return [], []

        # Compute position penalty
        base_pos = mask_positions[0]
        distances = mx.array([pos - base_pos for pos in mask_positions], dtype=mx.float32)
        position_penalty = distances * self.params.pos_penalty_factor
        adjusted_entropy = entropy + position_penalty
        mx.eval(adjusted_entropy)

        # Get greedy (most likely) prediction for each position
        top_predictions = mx.argmax(logits, axis=-1)
        mx.eval(top_predictions)

        # Sort positions by adjusted entropy (lowest first)
        sorted_indices = mx.argsort(adjusted_entropy)
        mx.eval(sorted_indices)

        # Greedily select positions with unique predictions
        selected_indices = []
        selected_positions = []
        seen_tokens = set()

        for i in range(num_positions):
            idx = int(sorted_indices[i].item())
            adj_ent = float(adjusted_entropy[idx].item())

            # Check entropy threshold
            if self.params.entropy_threshold is not None:
                if adj_ent >= self.params.entropy_threshold:
                    break  # Remaining positions are too uncertain

            predicted_token = int(top_predictions[idx].item())

            # Only select if this token hasn't been predicted by a higher-confidence position
            if predicted_token not in seen_tokens:
                selected_indices.append(idx)
                selected_positions.append(mask_positions[idx])
                seen_tokens.add(predicted_token)

                # Check max positions limit
                if self.params.max_tokens_per_step is not None:
                    if len(selected_indices) >= self.params.max_tokens_per_step:
                        break

        return selected_positions, selected_indices

    def process_mask_logits(
        self,
        logits: mx.array,
        mask_positions: List[int],
        window_offset: int = 0,
    ) -> Tuple[List[int], List[int], mx.array]:
        """
        Process logits for mask positions and select which to fill.

        Args:
            logits: Logits for mask positions [num_mask_positions, vocab_size]
            mask_positions: Logical indices of mask positions in window
            window_offset: Offset for position penalty

        Returns:
            Tuple of:
            - selected_positions: Logical window indices to fill
            - sampled_tokens: Token IDs to place at selected positions
            - entropy: Entropy values for all mask positions
        """
        if len(mask_positions) == 0:
            return [], [], mx.array([])

        # Compute entropy
        entropy = self.compute_entropy(logits)
        mx.eval(entropy)

        # Use diversity-aware selection if enabled
        if self.params.diversity_aware:
            selected_positions, selected_indices = self.select_diverse_positions(
                logits, entropy, mask_positions
            )
        else:
            # Legacy: select positions based on entropy threshold only
            selected_positions, _ = self.select_positions_to_fill(
                entropy, mask_positions, window_offset
            )
            selected_indices = [mask_positions.index(pos) for pos in selected_positions]

        # Ensure at least min_tokens_per_step are selected
        if len(selected_positions) < self.params.min_tokens_per_step:
            # Fall back to entropy-based selection without diversity constraint
            sorted_indices = mx.argsort(entropy)
            mx.eval(sorted_indices)
            n_select = min(self.params.min_tokens_per_step, len(mask_positions))
            selected_indices = [int(sorted_indices[i].item()) for i in range(n_select)]
            selected_positions = [mask_positions[i] for i in selected_indices]

        if len(selected_positions) == 0:
            return [], [], entropy

        # Sample tokens for selected positions
        selected_logits = logits[mx.array(selected_indices)]
        sampled_tokens = self.sample_token(selected_logits)

        # Convert to list
        if sampled_tokens.ndim == 0:
            sampled_tokens_list = [int(sampled_tokens.item())]
        else:
            sampled_tokens_list = [int(sampled_tokens[i].item()) for i in range(len(selected_positions))]

        return selected_positions, sampled_tokens_list, entropy


def create_sampler(
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    entropy_threshold: Optional[float] = None,
    pos_penalty_factor: float = 0.1,
    min_tokens_per_step: int = 1,
    max_tokens_per_step: Optional[int] = None,
    diversity_aware: bool = True,
) -> WeDLMSampler:
    """Factory function to create a WeDLMSampler with specified parameters."""
    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        entropy_threshold=entropy_threshold,
        pos_penalty_factor=pos_penalty_factor,
        min_tokens_per_step=min_tokens_per_step,
        max_tokens_per_step=max_tokens_per_step,
        diversity_aware=diversity_aware,
    )
    return WeDLMSampler(params)
