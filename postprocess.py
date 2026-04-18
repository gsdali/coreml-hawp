"""
Post-processing for HAWP-v2 CoreML output.

Takes the four dense tensors produced by ``hawp_v2_512.mlpackage`` and runs
the HAT-field decoder + line refinement stage in PyTorch on CPU. These
layers cannot be traced into a CoreML mlprogram because they use
``torch.unique(..., dim=0)``, data-dependent ``.item()`` calls, and NumPy
helpers. Keeping them out of the .mlpackage preserves ANE dispatch on the
backbone (the heavy compute) and matches PLAN.md's documented fallback.

Weights needed by ``fc2`` / ``fc2_res`` / ``fc2_head`` and the ``tspan``
buffer are shipped alongside the mlpackage in ``hawp_v2_postprocess.pt``.

Decoding code is adapted from cherubicXN/hawp (MIT), ``hawp/fsl/model/models.py``
at commit 92ae446.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _argsort2d(arr: np.ndarray) -> np.ndarray:
    return np.dstack(np.unravel_index(np.argsort(arr.ravel()), arr.shape))[0]


def _nms_j(heatmap: np.ndarray) -> np.ndarray:
    DX = [0, 0, 1, -1, 1, 1, -1, -1]
    DY = [1, -1, 0, 0, 1, -1, 1, -1]
    heatmap = heatmap.copy()
    disable = np.zeros_like(heatmap, dtype=bool)
    for x, y in _argsort2d(heatmap):
        for dx, dy in zip(DX, DY):
            xp, yp = x + dx, y + dy
            if not (0 <= xp < heatmap.shape[0] and 0 <= yp < heatmap.shape[1]):
                continue
            if heatmap[x, y] >= heatmap[xp, yp]:
                disable[xp, yp] = True
    heatmap[disable] *= 0.6
    return heatmap


def _post_jheatmap(heatmap: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    heatmap = _nms_j(heatmap)
    v0 = _argsort2d(-heatmap)[:1000]
    confidence = -np.sort(-heatmap.ravel())[:1000]
    keep = np.where(confidence >= 1e-2)[0]
    if len(keep) == 0:
        return np.zeros((0, 3))
    confidence = confidence[keep]
    if offset is not None:
        v0 = np.array([v + offset[:, v[0], v[1]] for v in v0])
    v0 = v0[keep] + 0.5
    return np.hstack((v0, confidence[:, np.newaxis]))


def _non_maximum_suppression(a: torch.Tensor) -> torch.Tensor:
    ap = F.max_pool2d(a, 3, stride=1, padding=1)
    mask = (a == ap).float().clamp(min=0.0)
    return a * mask


def _get_junctions(jloc: torch.Tensor, joff: torch.Tensor, topk: int = 300, th: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = jloc.size(1), jloc.size(2)
    jloc = jloc.reshape(-1)
    joff = joff.reshape(2, -1)
    scores, index = torch.topk(jloc, k=topk)
    y = torch.div(index, width, rounding_mode="trunc").float() + torch.gather(joff[1], 0, index) + 0.5
    x = (index % width).float() + torch.gather(joff[0], 0, index) + 0.5
    junctions = torch.stack((x, y)).t()
    return junctions[scores > th], scores[scores > th]


def _hafm_decoding(
    md_maps: torch.Tensor,
    dis_maps: torch.Tensor,
    residual_maps: torch.Tensor | None,
    scale: float,
    use_residual: int,
    flatten: bool = True,
) -> torch.Tensor:
    device = md_maps.device
    batch_size, _, height, width = md_maps.shape
    _y = torch.arange(0, height, device=device).float()
    _x = torch.arange(0, width, device=device).float()
    y0, x0 = torch.meshgrid(_y, _x, indexing="ij")
    y0 = y0[None, None]
    x0 = x0[None, None]
    sign_pad = torch.arange(-use_residual, use_residual + 1, device=device, dtype=torch.float32).reshape(1, -1, 1, 1)
    if residual_maps is not None:
        residual = residual_maps * sign_pad
        distance_fields = dis_maps + residual
    else:
        distance_fields = dis_maps
    distance_fields = distance_fields.clamp(min=0, max=1.0)
    md_un = (md_maps[:, :1] - 0.5) * np.pi * 2
    st_un = md_maps[:, 1:2] * np.pi / 2.0
    ed_un = -md_maps[:, 2:3] * np.pi / 2.0
    cs_md = md_un.cos()
    ss_md = md_un.sin()
    y_st = torch.tan(st_un)
    y_ed = torch.tan(ed_un)
    x_st_rotated = (cs_md - ss_md * y_st) * distance_fields * scale
    y_st_rotated = (ss_md + cs_md * y_st) * distance_fields * scale
    x_ed_rotated = (cs_md - ss_md * y_ed) * distance_fields * scale
    y_ed_rotated = (ss_md + cs_md * y_ed) * distance_fields * scale
    x_st_final = (x_st_rotated + x0).clamp(min=0, max=width - 1)
    y_st_final = (y_st_rotated + y0).clamp(min=0, max=height - 1)
    x_ed_final = (x_ed_rotated + x0).clamp(min=0, max=width - 1)
    y_ed_final = (y_ed_rotated + y0).clamp(min=0, max=height - 1)
    lines = torch.stack((x_st_final, y_st_final, x_ed_final, y_ed_final), dim=-1)
    if flatten:
        lines = lines.reshape(batch_size, -1, 4)
    return lines


class HAWPDecoder(nn.Module):
    """Reconstructs lines + junctions from HAWP-v2 backbone tensors.

    Parameters
    ----------
    postprocess_pt : path
        Path to ``hawp_v2_postprocess.pt`` (shipped alongside the mlpackage),
        which holds ``fc2``/``fc2_res``/``fc2_head`` weights plus the
        hyperparameters needed to replay ``forward_test``'s tail.
    """

    def __init__(self, postprocess_pt: str | Path) -> None:
        super().__init__()
        ckpt: dict[str, Any] = torch.load(postprocess_pt, map_location="cpu", weights_only=False)

        n_pts0 = ckpt["n_pts0"]
        dim_junction_feature = ckpt["dim_junction_feature"]
        dim_edge_feature = ckpt["dim_edge_feature"]
        dim_fc = ckpt["dim_fc"]

        fc2_in = dim_junction_feature * 2 + (n_pts0 - 2) * dim_edge_feature * 2
        fc2 = [nn.Linear(fc2_in, dim_fc)]
        for _ in range(2):
            fc2.append(nn.ReLU())
            fc2.append(nn.Linear(dim_fc, dim_fc))
        self.fc2 = nn.Sequential(*fc2)
        self.fc2_res = nn.Sequential(
            nn.Linear(2 * (n_pts0 - 2) * dim_edge_feature, dim_fc),
            nn.ReLU(),
        )
        self.fc2_head = nn.Linear(dim_fc, 2 if ckpt["loi_cls_type"] == "softmax" else 1)

        self.fc2.load_state_dict(ckpt["fc2"])
        self.fc2_res.load_state_dict(ckpt["fc2_res"])
        self.fc2_head.load_state_dict(ckpt["fc2_head"])

        self.register_buffer("tspan", ckpt["tspan"])
        self.loi_cls_type = ckpt["loi_cls_type"]
        self.n_pts0 = n_pts0
        self.use_residual = int(ckpt["use_residual"])
        self.j2l_threshold = ckpt["j2l_threshold"]
        self.jhm_threshold = ckpt["jhm_threshold"]
        self.n_out_junc = ckpt["n_out_junc"]
        self.topk_junctions = ckpt["topk_junctions"]
        self.hafm_dis_th = ckpt["hafm_dis_th"]

        self.eval()

    def _bilinear_sampling(self, features: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        h, w = features.size(1), features.size(2)
        px, py = points[:, 0], points[:, 1]
        px0 = px.floor().clamp(min=0, max=w - 1)
        py0 = py.floor().clamp(min=0, max=h - 1)
        px1 = (px0 + 1).clamp(min=0, max=w - 1)
        py1 = (py0 + 1).clamp(min=0, max=h - 1)
        px0l, py0l, px1l, py1l = px0.long(), py0.long(), px1.long(), py1.long()
        return (
            features[:, py0l, px0l] * (py1 - py) * (px1 - px)
            + features[:, py1l, px0l] * (py - py0) * (px1 - px)
            + features[:, py0l, px1l] * (py1 - py) * (px - px0)
            + features[:, py1l, px1l] * (py - py0) * (px - px0)
        )

    def _compute_loi_features(self, features: torch.Tensor, lines: torch.Tensor) -> torch.Tensor:
        h, w = features.size(1), features.size(2)
        u, v = lines[:, :2], lines[:, 2:]
        tspan = self.tspan[..., 1:-1]
        sampled = u[:, :, None] * tspan + v[:, :, None] * (1 - tspan) - 0.5
        sampled = sampled.permute((0, 2, 1)).reshape(-1, 2)
        px, py = sampled[:, 0], sampled[:, 1]
        px0 = px.floor().clamp(min=0, max=w - 1)
        py0 = py.floor().clamp(min=0, max=h - 1)
        px1 = (px0 + 1).clamp(min=0, max=w - 1)
        py1 = (py0 + 1).clamp(min=0, max=h - 1)
        px0l, py0l, px1l, py1l = px0.long(), py0.long(), px1.long(), py1.long()
        xp = (
            features[:, py0l, px0l] * (py1 - py) * (px1 - px)
            + features[:, py1l, px0l] * (py - py0) * (px1 - px)
            + features[:, py0l, px1l] * (py1 - py) * (px - px0)
            + features[:, py1l, px1l] * (py - py0) * (px - px0)
        )
        xp = xp.reshape(features.shape[0], -1, tspan.numel()).permute(1, 0, 2).contiguous()
        return xp.flatten(1)

    def _wireframe_matcher(self, juncs_pred: torch.Tensor, lines_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cost1 = torch.sum((lines_pred[:, :2] - juncs_pred[:, None]) ** 2, dim=-1)
        cost2 = torch.sum((lines_pred[:, 2:] - juncs_pred[:, None]) ** 2, dim=-1)
        dis1, idx1 = cost1.min(dim=0)
        dis2, idx2 = cost2.min(dim=0)
        idx_min = torch.min(idx1, idx2)
        idx_max = torch.max(idx1, idx2)
        iskeep = idx_min < idx_max
        if self.j2l_threshold > 0:
            iskeep = iskeep * (dis1 < self.j2l_threshold) * (dis2 < self.j2l_threshold)
        idx_pairs = torch.stack((idx_min[iskeep], idx_max[iskeep]), dim=1)
        idx_pairs, inverse = torch.unique(idx_pairs, sorted=True, return_inverse=True, dim=0)
        perm = torch.arange(inverse.size(0), dtype=inverse.dtype, device=inverse.device)
        inverse, perm = inverse.flip([0]), perm.flip([0])
        perm = inverse.new_empty(idx_pairs.size(0)).scatter_(0, inverse, perm)
        lines_init = lines_pred[iskeep][perm]
        lines_adjusted = juncs_pred[idx_pairs].reshape(-1, 4)
        return lines_adjusted, lines_init, perm

    @torch.no_grad()
    def forward(
        self,
        heads: torch.Tensor,
        loi_features: torch.Tensor,
        loi_features_thin: torch.Tensor,
        loi_features_aux: torch.Tensor,
        orig_height: int,
        orig_width: int,
    ) -> dict[str, torch.Tensor]:
        md_pred = heads[:, :3].sigmoid()
        dis_pred = heads[:, 3:4].sigmoid()
        res_pred = heads[:, 4:5].sigmoid()
        jloc_pred = heads[:, 5:7].softmax(1)[:, 1:]
        joff_pred = heads[:, 7:9].sigmoid() - 0.5

        lines_pred = _hafm_decoding(
            md_pred,
            dis_pred,
            res_pred if self.use_residual else None,
            scale=self.hafm_dis_th,
            use_residual=self.use_residual,
        ).reshape(-1, 4)

        jloc_nms = _non_maximum_suppression(jloc_pred[0])
        topk = min(self.topk_junctions, int((jloc_nms > self.jhm_threshold).float().sum().item()))
        juncs_pred, juncs_score = _get_junctions(jloc_nms, joff_pred[0], topk=topk, th=self.jhm_threshold)

        lines_adjusted, lines_init, _perm = self._wireframe_matcher(juncs_pred, lines_pred)

        e1 = self._bilinear_sampling(loi_features[0], lines_adjusted[:, :2] - 0.5).t()
        e2 = self._bilinear_sampling(loi_features[0], lines_adjusted[:, 2:] - 0.5).t()
        f1 = self._compute_loi_features(loi_features_thin[0], lines_adjusted)
        f2 = self._compute_loi_features(loi_features_aux[0], lines_init)
        line_features = torch.cat((e1, e2, f1, f2), dim=-1)
        logits = self.fc2_head(self.fc2(line_features) + self.fc2_res(torch.cat((f1, f2), dim=-1)))
        if self.loi_cls_type == "softmax":
            scores = logits.softmax(dim=-1)[:, 1]
        else:
            scores = logits.sigmoid()[:, 0]

        sarg = torch.argsort(scores, descending=True)
        lines_final = lines_adjusted[sarg]
        score_final = scores[sarg]
        num_detection = min(int((score_final > 0.0).sum().item()), 1000)
        lines_final = lines_final[:num_detection]
        score_final = score_final[:num_detection]

        h_out, w_out = heads.shape[-2], heads.shape[-1]
        sx = orig_width / w_out
        sy = orig_height / h_out
        scale_vec = torch.tensor([sx, sy, sx, sy], dtype=torch.float32, device=heads.device).reshape(1, 4)
        lines_final = lines_final * scale_vec
        juncs_final = juncs_pred * scale_vec[:, :2]

        return {
            "lines_pred": lines_final,
            "lines_score": score_final,
            "juncs_pred": juncs_final,
            "juncs_score": juncs_score,
            "height": orig_height,
            "width": orig_width,
        }
