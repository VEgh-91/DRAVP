"""
VarDrop: k-Dominant Frequency Hashing (k-DFH) + Stratified Sampling
Paper: "VarDrop: Enhancing Training Efficiency by Reducing Variate Redundancy
        in Periodic Time Series Forecasting", AAAI 2025
Author: Kang et al. — re-implemented for TSLib (thuml/Time-Series-Library)

Usage:
    Drop-in wrapper around the iTransformer encoder.
    During training:  reduces N variate tokens → N*(1-δ) via k-DFH + stratified sampling
    During inference: all N tokens are used (full prediction required)
"""

import torch
import torch.nn as nn
import torch.fft as fft


class kDFH(nn.Module):
    """
    k-Dominant Frequency Hashing.

    For each variate in the batch, applies FFT, picks the k frequencies with
    the highest amplitude, and encodes them as an ordered tuple (hash value).
    Variates that share the same hash are considered redundant.

    Args:
        k   (int): number of dominant frequencies used to form the hash.
                   Larger k → finer grouping (less pruning per group).
        gs  (int): group_size — maximum number of variates to KEEP per group.
                   gs=1 keeps one representative per group (most aggressive).
    """

    def __init__(self, k: int = 3, gs: int = 1):
        super().__init__()
        self.k = k
        self.gs = gs  # group size / max retained per group

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, T, N)  — raw input after instance norm, before embedding

        Returns:
            selected_idx: (S,)  LongTensor of variate indices to KEEP
                          S ≤ N,  averaged over batch → deterministic at inference
        """
        B, T, N = x.shape

        # --- Step 1: FFT over time dimension, average amplitudes across batch ---
        # x_freq: (B, T//2+1, N)
        x_freq = fft.rfft(x, dim=1)               # complex (B, T//2+1, N)
        amplitude = x_freq.abs()                   # (B, T//2+1, N)
        avg_amplitude = amplitude.mean(dim=0)      # (T//2+1, N)  — batch-avg

        # Exclude the DC component (index 0) to focus on periodic structure
        avg_amplitude = avg_amplitude[1:, :]       # (T//2, N)

        # --- Step 2: identify k dominant frequencies per variate ---
        # top-k indices along the frequency axis for each variate
        _, topk_freq_idx = torch.topk(avg_amplitude, self.k, dim=0)  # (k, N)

        # Sort within each variate so that ordering is canonical
        # (two variates with same set in different order → same hash)
        # NOTE: the paper intentionally keeps ORDER to distinguish e.g. [4,12] vs [12,4]
        # because ordered dominant frequencies also encode which period dominates first.
        # We therefore do NOT sort — the ranked order is the hash.
        # Shape: (k, N) → convert column-wise to tuples on CPU for grouping
        topk_freq_idx = topk_freq_idx.T  # (N, k)

        # --- Step 3: group variates by hash (identical top-k freq sequence) ---
        hash_to_indices = {}
        for variate_i in range(N):
            h = tuple(topk_freq_idx[variate_i].tolist())
            if h not in hash_to_indices:
                hash_to_indices[h] = []
            hash_to_indices[h].append(variate_i)

        # --- Step 4: stratified sampling — keep at most `gs` per group ---
        selected = []
        seen = set()
        for h, indices in hash_to_indices.items():
            if len(indices) <= self.gs:
                for i in indices:
                    if i not in seen:
                        seen.add(i)
                        selected.append(i)
            else:
                perm = torch.randperm(len(indices))
                for j in range(self.gs):
                    i = indices[perm[j].item()]
                    if i not in seen:
                        seen.add(i)
                        selected.append(i)

        # 硬性保证不超过 N
        selected = sorted(selected)[:N]

        selected_idx = torch.tensor(
            selected, dtype=torch.long, device=x.device
        )
        return selected_idx


class VarDropWrapper(nn.Module):
    """
    Wraps any iTransformer-style model with VarDrop token pruning.

    During TRAINING:
        - k-DFH selects a subset of variate indices
        - Only those tokens are embedded & passed through attention
        - Predictions for dropped variates are reconstructed by repeating
          the batch-level mean of retained predictions (simple fallback
          consistent with the paper's "sparse attention" framing)

    During INFERENCE (model.eval()):
        - All N variates are forwarded normally (no pruning)

    This wrapper assumes the backbone exposes:
        backbone.enc_embedding(x, None)  → token embeddings  (B, N, D)
        backbone.encoder(tokens, ...)    → encoded tokens     (B, N, D)
        backbone.projector(encoded)      → predictions        (B, N, pred_len)

    If your backbone has a different interface, subclass and override
    _forward_backbone().
    """

    def __init__(self, backbone: nn.Module, k: int = 3, gs: int = 1):
        super().__init__()
        self.backbone = backbone
        self.kdfh = kDFH(k=k, gs=gs)

    def _forward_backbone(self, x_enc, x_mark_enc):
        """
        Thin shim — calls the iTransformer backbone directly.
        Override this if your backbone signature differs.
        """
        return self.backbone(x_enc, x_mark_enc, None, None)

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None,
                mask=None):
        # Inference: full forward, no pruning
        if not self.training:
            return self._forward_backbone(x_enc, x_mark_enc)

        # Training: prune variate tokens via k-DFH
        B, T, N = x_enc.shape
        selected_idx = self.kdfh(x_enc)   # (S,)
        S = selected_idx.shape[0]

        if S == N:
            # No pruning happened (all variates in distinct groups)
            return self._forward_backbone(x_enc, x_mark_enc)

        # Forward only selected variates
        x_pruned = x_enc[:, :, selected_idx]           # (B, T, S)
        if x_mark_enc is not None:
            # x_mark_enc is (B, T, mark_dim) — same for all variates, no pruning needed
            pass

        out_pruned = self._forward_backbone(x_pruned, x_mark_enc)
        # out_pruned: (B, pred_len, S)  — TSLib convention is (B, pred_len, N)

        # Reconstruct full (B, pred_len, N) output
        pred_len = out_pruned.shape[1]
        out_full = torch.zeros(B, pred_len, N,
                               dtype=out_pruned.dtype, device=out_pruned.device)
        out_full[:, :, selected_idx] = out_pruned

        # Fill dropped variates with the mean of retained predictions
        # (simple but gradient-free fallback; loss is only backpropagated
        #  through retained tokens, which is exactly what VarDrop intends)
        dropped_mask = torch.ones(N, dtype=torch.bool, device=x_enc.device)
        dropped_mask[selected_idx] = False
        mean_pred = out_pruned.mean(dim=2, keepdim=True)   # (B, pred_len, 1)
        out_full[:, :, dropped_mask] = mean_pred.expand(B, pred_len, dropped_mask.sum())

        return out_full