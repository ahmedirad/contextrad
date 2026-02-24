"""
Vision Attention Heatmaps for MedGemma's SigLIP Vision Encoder

Extracts self-attention weights from the last N SigLIP encoder layers,
computes per-patch attention scores (how much each patch is attended to),
and renders them as a smoothed clinical heatmap overlay.

Architecture:
  SiglipVisionTransformer → 27 encoder layers → SiglipAttention (16 heads, head_dim=72)
  Input 896x896 → patch 14x14 → 64x64 grid = 4096 tokens (no CLS token)

This replaces the naive activation-norm approach which produced uniform grids.
"""

import numpy as np
import PIL.Image
import torch
import cv2
from typing import Optional, Tuple


NUM_LAYERS_TO_AGGREGATE = 4
NUM_HEADS = 16
HEAD_DIM = 72
BORDER_MARGIN = 4  # patches to suppress at each edge (removes positional bias artifacts)


class MedGemmaGradCAM:
    """
    Extract self-attention heatmaps from MedGemma's SigLIP vision encoder.

    Hooks into Q and K projections of the last N encoder layers,
    manually computes attention weights (softmax(QK^T/sqrt(d))),
    aggregates across heads (mean) and layers (mean), suppresses
    border-patch positional bias, then renders a smoothed overlay
    highlighting regions of clinical interest.
    """

    def __init__(self, pipe):
        self.pipe = pipe
        self.model = pipe.model
        self._captured = {}
        self._hooks = []

    def _get_encoder_layers(self):
        return self.model.model.vision_tower.vision_model.encoder.layers

    def _register_hooks(self):
        self._remove_hooks()
        self._captured = {}
        layers = self._get_encoder_layers()

        for i in range(1, NUM_LAYERS_TO_AGGREGATE + 1):
            layer = layers[-i]
            sa = layer.self_attn
            idx = -i

            def make_hooks(layer_idx):
                def q_hook(module, input, output):
                    self._captured[f'Q_{layer_idx}'] = output.detach().float()
                def k_hook(module, input, output):
                    self._captured[f'K_{layer_idx}'] = output.detach().float()
                return q_hook, k_hook

            qh, kh = make_hooks(idx)
            self._hooks.append(sa.q_proj.register_forward_hook(qh))
            self._hooks.append(sa.k_proj.register_forward_hook(kh))

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _compute_attention_map(self) -> Optional[np.ndarray]:
        """Compute spatial attention map from captured Q/K tensors.

        Aggregates across heads with mean (not max) to dilute single-head
        positional biases, then suppresses border patches to remove the
        corner/edge attention artifacts inherent in SigLIP's positional encoding.
        """
        all_spatial = []

        for i in range(1, NUM_LAYERS_TO_AGGREGATE + 1):
            idx = -i
            Q = self._captured.get(f'Q_{idx}')
            K = self._captured.get(f'K_{idx}')
            if Q is None or K is None:
                continue

            batch, seq_len, embed_dim = Q.shape
            Q = Q.view(1, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            K = K.view(1, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            scale = HEAD_DIM ** -0.5

            attn_per_head = []
            for h in range(NUM_HEADS):
                qh = Q[0, h]
                kh = K[0, h]
                attn_h = torch.softmax(torch.matmul(qh, kh.T) * scale, dim=-1)
                attn_per_head.append(attn_h.sum(dim=0))

            head_stack = torch.stack(attn_per_head, dim=0)  # (heads, seq_len)
            mean_across_heads = head_stack.mean(dim=0)       # (seq_len,)
            all_spatial.append(mean_across_heads)

        if not all_spatial:
            return None

        combined = torch.stack(all_spatial, dim=0).mean(dim=0)
        seq_len = combined.shape[0]
        n = int(np.sqrt(seq_len))
        if n * n != seq_len:
            return None

        spatial = combined[:n * n].reshape(n, n).cpu().numpy()

        # Suppress border patches to remove positional bias artifacts
        m = BORDER_MARGIN
        if m > 0 and n > 2 * m:
            interior = spatial[m:-m, m:-m]
            border_fill = float(np.median(interior))
            spatial[:m, :] = border_fill
            spatial[-m:, :] = border_fill
            spatial[:, :m] = border_fill
            spatial[:, -m:] = border_fill

        # Log-scale to compress extreme dynamic range
        spatial_log = np.log1p(spatial * 1000)
        spatial_norm = (spatial_log - spatial_log.min()) / (spatial_log.max() - spatial_log.min() + 1e-8)

        # Smooth at grid level to reduce patch-boundary noise
        spatial_smooth = cv2.GaussianBlur(spatial_norm.astype(np.float32), (5, 5), 1.5)

        # Power transform for mild contrast enhancement
        spatial_final = np.power(spatial_smooth, 1.5)
        spatial_final = spatial_final / (spatial_final.max() + 1e-8)

        return spatial_final

    def generate_heatmap(
        self,
        image: PIL.Image.Image,
        prompt: str = "Describe all abnormal findings in this medical image.",
        target_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Generate an attention heatmap for the given image.

        Returns:
            heatmap: (H, W) numpy array with values 0-1
        """
        if target_size is None:
            target_size = image.size[::-1]  # (H, W)

        self._register_hooks()

        try:
            content = [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]
            messages = [{"role": "user", "content": content}]

            with torch.inference_mode():
                _ = self.pipe(text=messages, max_new_tokens=1)

            spatial = self._compute_attention_map()
            if spatial is None:
                return np.zeros(target_size, dtype=np.float32)

            # Resize to target dimensions
            hm = cv2.resize(spatial.astype(np.float32), (target_size[1], target_size[0]),
                            interpolation=cv2.INTER_CUBIC)

            # Final smoothing at full resolution for clean appearance
            kw = min(31, max(3, target_size[1] // 50 * 2 + 1))
            kh = min(31, max(3, target_size[0] // 50 * 2 + 1))
            if kw % 2 == 0:
                kw += 1
            if kh % 2 == 0:
                kh += 1
            hm = cv2.GaussianBlur(hm, (kw, kh), 0)

            return hm

        finally:
            self._remove_hooks()
            self._captured = {}

    @staticmethod
    def _warm_colormap(value: np.ndarray) -> np.ndarray:
        """Map 0-1 values to a warm-only colormap: transparent → yellow → orange → red.

        Returns (H, W, 3) uint8 RGB array.
        """
        r = np.clip(value * 2.0, 0, 1)
        g = np.clip(value * 1.5 - 0.2, 0, 0.9) * (1 - value * 0.5)
        b = np.zeros_like(value)
        return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    def heatmap_to_overlay(
        self,
        image: PIL.Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        percentile_threshold: float = 80.0,
    ) -> PIL.Image.Image:
        """
        Overlay a heatmap on the original image using a warm-only colormap.

        Only shows regions above the percentile threshold, with intensity-scaled
        alpha blending so the hottest regions are most vivid and lower regions
        fade out smoothly. No blue/cold colors.
        """
        img_arr = np.array(image.convert("RGB"))
        h, w = img_arr.shape[:2]

        hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

        threshold = np.percentile(hm_resized, percentile_threshold)
        mask = hm_resized > threshold

        if not mask.any():
            return image

        visible = np.where(mask, hm_resized, 0.0)
        vmin = threshold
        vmax = float(hm_resized.max())
        if vmax - vmin < 1e-6:
            return image
        normalized = np.clip((visible - vmin) / (vmax - vmin), 0, 1)

        colored = self._warm_colormap(normalized)

        per_pixel_alpha = normalized * alpha
        per_pixel_alpha_3d = np.stack([per_pixel_alpha] * 3, axis=-1)

        blended = img_arr.astype(np.float32) * (1 - per_pixel_alpha_3d) + colored.astype(np.float32) * per_pixel_alpha_3d
        result = np.clip(blended, 0, 255).astype(np.uint8)

        return PIL.Image.fromarray(result)

    def generate_overlay(
        self,
        image: PIL.Image.Image,
        prompt: str = "Describe all abnormal findings in this medical image.",
        alpha: float = 0.45,
    ) -> Tuple[PIL.Image.Image, np.ndarray]:
        """Generate heatmap and overlay in one call."""
        heatmap = self.generate_heatmap(image, prompt=prompt)
        overlay = self.heatmap_to_overlay(image, heatmap, alpha=alpha)
        return overlay, heatmap
