import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
from transformers import AutoModel

from models.conch_custom import PromptLearner, TextEncoder


_CONCH_CACHE: Dict[Tuple[str, Optional[str], str], nn.Module] = {}
LEVELS = ("cell", "tissue")


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_scores(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def load_conch_model(model_name="conch_ViT-B-16", checkpoint_path=None, device=None):
    device = device or default_device()
    key = (model_name, checkpoint_path, str(device))
    if key not in _CONCH_CACHE:
        kwargs = {}
        if checkpoint_path:
            kwargs["checkpoint_path"] = checkpoint_path
        model, _ = create_model_from_pretrained(model_name, **kwargs)
        model = model.to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        _CONCH_CACHE[key] = model
    return _CONCH_CACHE[key]


def load_slide_encoder(model_name, revision=None):
    """Load a frozen slide encoder from the Hugging Face Hub or a local directory."""
    kwargs = {"trust_remote_code": True}
    if revision and not os.path.isdir(model_name):
        kwargs["revision"] = revision
    return AutoModel.from_pretrained(model_name, **kwargs)


# --------------------------------------------------------------------------- AdaSP loss


class AdaSPLoss:
    """
    Adaptive sparse pairwise (AdaSP) loss on the learnable-prompt anchors.

    Works for any number of classes and for classes with different numbers of
    descriptions. With equally many descriptions per class it is numerically the
    same as the block (Kronecker) formulation of the original AdaSP implementation.
    """

    def __init__(self, device, temp=0.04, loss_type="adasp"):
        self.device = torch.device(device)
        self.temp = temp
        self.loss_type = loss_type

    def __call__(self, feats, targets):
        targets = torch.as_tensor(targets, device=feats.device)
        feat_q = F.normalize(feats, dim=1)
        scale = 1.0 / self.temp

        # As in the original AdaSP implementation, everything after the similarity matrix is
        # computed in float64 (the original block masks were float64 numpy arrays).
        classes = torch.unique(targets)
        member = (targets[:, None] == classes[None, :]).to(torch.float64)  # [N, K]
        n_id = classes.numel()

        sf_sim_qq = torch.matmul(feat_q, feat_q.T) * scale
        same = member @ member.T  # 1 within a class, 0 across classes
        sim_exp = torch.exp(sf_sim_qq.to(torch.float64) * (1.0 - 2.0 * same))  # exp(-s) within, exp(s) across

        eye_k = torch.eye(n_id, device=feat_q.device, dtype=torch.float64)

        # class-to-class sums; the diagonal becomes the hardest-positive term 1 / sum_{m,n} exp(-s_mn)
        id_sim_hh = member.T @ sim_exp @ member
        pos_hh = torch.where(eye_k > 0, id_sim_hh, torch.ones_like(id_sim_hh))
        id_sim_hh = id_sim_hh * (1 - eye_k) + (1.0 / pos_hh) * eye_k
        id_sim_hh_l1 = F.normalize(id_sim_hh, p=1, dim=1)

        # instance-to-class sums; positives become sum_m 1 / sum_n exp(-s_mn) (least-hard positive)
        id_sim_he = sim_exp @ member  # [N, K]
        pos_he = torch.where(member > 0, id_sim_he, torch.ones_like(id_sim_he))
        id_sim_he = id_sim_he * (1 - member) + (1.0 / pos_he) * member
        id_sim_he = member.T @ id_sim_he  # [K, K]
        id_sim_he_l1 = F.normalize(id_sim_he, p=1, dim=1)

        l_sim = torch.log(torch.diag(id_sim_hh))
        s_sim = torch.log(torch.diag(id_sim_he))

        weight_sim_hh = l_sim.detach() / scale
        weight_sim_he = s_sim.detach() / scale
        wt_l = 2 * weight_sim_he.mul(weight_sim_hh) / (weight_sim_hh + weight_sim_he)
        wt_l = torch.where(weight_sim_hh < 0, torch.zeros_like(wt_l), wt_l)
        both_sim = l_sim.mul(wt_l) + s_sim.mul(1 - wt_l)

        adaptive_pos = torch.diag(torch.exp(both_sim))
        adaptive_sim_mat = adaptive_pos.mul(eye_k) + id_sim_he.mul(1 - eye_k)
        adaptive_sim_mat_l1 = F.normalize(adaptive_sim_mat, p=1, dim=1)

        if self.loss_type == "sp-h":
            return -torch.log(torch.diag(id_sim_hh_l1)).mean()
        if self.loss_type == "sp-lh":
            return -torch.log(torch.diag(id_sim_he_l1)).mean()
        return -torch.log(torch.diag(adaptive_sim_mat_l1)).mean()


# --------------------------------------------------------------------------- KIS scores


def class_means(anchors, sizes):
    if anchors.shape[0] != sum(sizes):
        raise ValueError(f"{anchors.shape[0]} anchors but class sizes {list(sizes)}")
    return torch.stack([group.mean(dim=0) for group in torch.split(anchors, list(sizes), dim=0)])


def task_relevance(patch_features, anchors, sizes):
    """TRS: similarity of each (L2-normalised) patch feature to the mean class anchor, z-scored."""
    mean_anchor = F.normalize(class_means(anchors, sizes).mean(dim=0, keepdim=True), dim=-1)
    return normalize_scores((patch_features @ mean_anchor.T).squeeze(-1))


def task_discriminability(patch_features, anchors, sizes, label_pairs=None):
    """
    TDS = ||M_R p|| / ||M_R||_F, z-scored.

    Single-label tasks with K classes: the rows of M_R are the centred class anchors
    mu_k - mean_j mu_j. For K = 2 this equals |p . dF| / ||dF||, the projection onto the
    difference anchor.

    Multi-label tasks: ``label_pairs`` lists (negative group, positive group) indices,
    one pair per binary label; the rows of M_R are the unit difference anchors of the
    labels, so the score is the root mean square of the per-label binary scores.
    """
    mu = class_means(anchors, sizes)
    if label_pairs is None:
        m = mu - mu.mean(dim=0, keepdim=True)
    else:
        m = torch.stack([F.normalize(mu[pos] - mu[neg], dim=0) for neg, pos in label_pairs])
    score = (patch_features @ m.T).norm(dim=1) / (m.norm() + 1e-12)
    return normalize_scores(score)


# --------------------------------------------------------------------------- model


class PathSculptBase(nn.Module):
    """
    Shared PathSculpt logic: knowledge anchors with learnable prompts (AdaSP),
    knowledge-anchored importance sampling (KIS) on up to ``candidate_num`` evenly
    spaced candidates, and differentiable Gumbel top-k selection. Subclasses provide
    the frozen slide encoder (``encode_slide``) and attach KTM to it.
    """

    def __init__(
        self,
        input_dim,
        n_classes,
        classifier_dim,
        ds_num=256,
        is_temp=1.0,
        concepts_path=None,
        n_ctx=4,
        conch_model_name="conch_ViT-B-16",
        conch_checkpoint=None,
        gumbel_tau=1.0,
        candidate_num=2048,
        sim_weights=(0.5, 0.5),
        lda_weights=(0.5, 0.5),
        wavg_w_lda=0.2,
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.ds_num = ds_num
        self.is_temp = is_temp
        self.n_ctx = n_ctx
        self.gumbel_tau = gumbel_tau
        self.candidate_num = candidate_num
        self.concepts_path = concepts_path
        self.sim_weights = tuple(float(w) for w in sim_weights)
        self.lda_weights = tuple(float(w) for w in lda_weights)
        self.wavg_w_lda = float(wavg_w_lda)
        if len(self.sim_weights) != len(LEVELS) or len(self.lda_weights) != len(LEVELS):
            raise ValueError("sim_weights and lda_weights need one value per level (cell, tissue).")

        self.classifier = nn.Linear(classifier_dim, n_classes)

        device = default_device()
        conch_model = load_conch_model(conch_model_name, conch_checkpoint, device=device)
        self._init_concepts(concepts_path, conch_model, n_ctx, device)
        self.adasp_loss = AdaSPLoss(device=device, temp=0.04, loss_type="adasp")

    def _init_concepts(self, concepts_path, conch_model, n_ctx, device):
        if concepts_path is None:
            raise ValueError("--concepts_path is required for PathSculpt.")

        with open(concepts_path, "r") as f:
            concepts = json.load(f)

        self.desc_cell = concepts["desc_cell"]
        self.desc_tissue = concepts["desc_tissue"]
        self.group_sizes = {
            "cell": [len(g) for g in self.desc_cell],
            "tissue": [len(g) for g in self.desc_tissue],
        }
        n_groups = {len(v) for v in self.group_sizes.values()}
        if len(n_groups) != 1 or min(n_groups) < 2:
            raise ValueError(f"Each level needs the same number (>= 2) of class groups, got {self.group_sizes}")

        # Optional multi-label tasks: [[neg_group, pos_group], ...], one pair per binary label.
        self.label_pairs = concepts.get("label_pairs")
        if self.label_pairs is not None:
            self.label_pairs = [tuple(int(i) for i in pair) for pair in self.label_pairs]

        all_prompts = self.desc_cell + self.desc_tissue
        self.anchor_cell = self._encode_prompt_groups(conch_model, self.desc_cell, device)
        self.anchor_tissue = self._encode_prompt_groups(conch_model, self.desc_tissue, device)

        if n_ctx > 0:
            conch_text = conch_model.text
            self.prompt_learner = nn.ModuleList([PromptLearner(prompt, conch_text, n_ctx) for prompt in all_prompts])
            self.tokenized_prompts = [learner.tokenized_prompts for learner in self.prompt_learner]
            self.text_encoder = TextEncoder(conch_text)
            for param in self.text_encoder.parameters():
                param.requires_grad = False

    @staticmethod
    def _encode_prompt_groups(conch_model, prompt_groups, device):
        anchors = []
        tokenizer = get_tokenizer()
        with torch.no_grad():
            for prompts in prompt_groups:
                tokenized = tokenize(texts=prompts, tokenizer=tokenizer).to(device)
                anchors.append(conch_model.encode_text(tokenized).detach())
        return torch.cat(anchors, dim=0)

    @staticmethod
    def _prompt_labels(prompt_groups, device):
        labels = []
        for idx, prompts in enumerate(prompt_groups):
            labels.extend([idx] * len(prompts))
        return torch.tensor(labels, device=device)

    def _update_learned_anchors(self, results_dict):
        if self.n_ctx <= 0:
            return

        patch_prompts = [learner() for learner in self.prompt_learner]
        sizes = [prompt.shape[0] for prompt in patch_prompts]
        all_prompts_batch = torch.cat(patch_prompts, dim=0)
        all_tokenized_batch = torch.cat(self.tokenized_prompts, dim=0).to(all_prompts_batch.device)
        all_anchors_flat = self.text_encoder(all_prompts_batch, all_tokenized_batch)
        anchor_groups = list(torch.split(all_anchors_flat, sizes, dim=0))

        n_cell = len(self.desc_cell)
        cell_groups = anchor_groups[:n_cell]
        tissue_groups = anchor_groups[n_cell:]

        device = all_anchors_flat.device
        prompt_loss_cell = self.adasp_loss(torch.cat(cell_groups, dim=0), self._prompt_labels(self.desc_cell, device))
        prompt_loss_tissue = self.adasp_loss(
            torch.cat(tissue_groups, dim=0), self._prompt_labels(self.desc_tissue, device)
        )
        results_dict["prompt_loss"] = (prompt_loss_cell + prompt_loss_tissue) / 2

        self.anchor_cell = torch.cat(cell_groups, dim=0)
        self.anchor_tissue = torch.cat(tissue_groups, dim=0)

    def _level_anchors(self):
        return {"cell": self.anchor_cell, "tissue": self.anchor_tissue}

    def compute_importance_weights(self, patch_features):
        """S^I = (1 - wavg_w_lda) * TRS + wavg_w_lda * TDS, each mixed over the cell and tissue levels and z-scored."""
        patch_features = F.normalize(patch_features, dim=-1)
        # anchors are plain tensors (not buffers), so follow the input device explicitly
        anchors = {k: v.to(patch_features.device) for k, v in self._level_anchors().items()}
        zeros = torch.zeros(patch_features.shape[0], device=patch_features.device, dtype=patch_features.dtype)

        trs = zeros
        for level, w in zip(LEVELS, self.sim_weights):
            if w != 0:
                trs = trs + w * task_relevance(patch_features, anchors[level], self.group_sizes[level])
        trs = normalize_scores(trs)

        if self.wavg_w_lda == 0:
            return normalize_scores(trs)

        tds = zeros
        for level, w in zip(LEVELS, self.lda_weights):
            if w != 0:
                tds = tds + w * normalize_scores(
                    task_discriminability(patch_features, anchors[level], self.group_sizes[level], self.label_pairs)
                )
        tds = normalize_scores(tds)
        return normalize_scores((1.0 - self.wavg_w_lda) * trs + self.wavg_w_lda * tds)

    def gumbel_softmax_topk(self, logits, k, tau=1.0, slide_id=None):
        """
        Gumbel top-k: a sample of k patches without replacement from softmax(logits),
        with a straight-through soft k-hot mask for the backward pass. At evaluation the
        Gumbel noise is seeded from the slide id, so every slide gets a fixed sample.
        """
        if self.training:
            u = torch.rand_like(logits).clamp(min=1e-10, max=1.0 - 1e-10)
        else:
            seed = 0
            if slide_id is not None:
                seed_bytes = hashlib.md5(str(slide_id).encode("utf-8")).digest()
                seed = int.from_bytes(seed_bytes[:4], byteorder="big") % (2**31 - 1)
            gen = torch.Generator(device=logits.device)
            gen.manual_seed(seed)
            u = torch.rand(logits.shape, generator=gen, device=logits.device, dtype=logits.dtype).clamp(
                min=1e-10,
                max=1.0 - 1e-10,
            )

        gumbel = -torch.log(-torch.log(u))
        perturbed = logits + gumbel
        _, topk_idx = torch.topk(perturbed, k, dim=-1)
        soft_mask = F.softmax(perturbed / tau, dim=-1) * k
        hard_mask = torch.zeros_like(logits).scatter_(0, topk_idx, 1.0)
        mask = hard_mask + (soft_mask - soft_mask.detach())
        return topk_idx, mask.gather(0, topk_idx)

    def importance_sampling(self, x1, x2, coords, ds_num, slide_id=None):
        weights = self.compute_importance_weights(x2)
        logits = weights / self.is_temp

        if ds_num < logits.shape[0]:
            sampled_indices, mask_at_selected = self.gumbel_softmax_topk(
                logits,
                ds_num,
                tau=self.gumbel_tau,
                slide_id=slide_id,
            )
        else:
            sampled_indices = torch.arange(logits.shape[0], device=logits.device)
            mask_at_selected = torch.ones(logits.shape[0], device=logits.device, dtype=logits.dtype)

        sort_order = torch.argsort(sampled_indices)
        sampled_indices = sampled_indices[sort_order]
        mask_at_selected = mask_at_selected[sort_order]

        x1_selected = x1[sampled_indices] * mask_at_selected.unsqueeze(-1)
        coords_selected = coords[sampled_indices]
        return x1_selected, coords_selected, sampled_indices, weights[sampled_indices], weights

    @staticmethod
    def _current_slide_id(slide_id):
        if isinstance(slide_id, (list, tuple)):
            return slide_id[0]
        return slide_id

    @staticmethod
    def _patch_size_value(patch_size_lv0):
        if patch_size_lv0 is None:
            return np.int64(512)
        return np.int64(np.asarray(patch_size_lv0).squeeze())

    def _prepare_tokens(self, x1, x2, coords):
        """Candidate step: keep at most ``candidate_num`` patches at evenly spaced positions (0 = keep all)."""
        n = x1.shape[0]
        if self.candidate_num and n > self.candidate_num:
            ds_idx = np.linspace(0, n - 1, self.candidate_num, dtype=np.int32)
            return x1[ds_idx], x2[ds_idx], coords[ds_idx]
        return x1, x2, coords

    def forward(
        self,
        x1,
        x2=None,
        label=None,
        coords=None,
        results_dict=None,
        slide_id=None,
        patch_size_lv0=None,
        **kwargs,
    ):
        if x2 is None:
            raise ValueError("x2 (VLM patch features) must be provided for PathSculpt importance scoring.")
        if coords is None:
            raise ValueError("coords must be provided for slide encoding.")
        if results_dict is None:
            results_dict = {}

        x1, x2, coords = self._prepare_tokens(x1, x2, coords)
        self._update_learned_anchors(results_dict)

        sampled_weights = torch.ones(x1.shape[0], device=x1.device, dtype=x1.dtype)
        if self.ds_num is not None:
            current_slide_id = self._current_slide_id(slide_id)
            x1, coords, sampled_indices, sampled_weights, all_weights = self.importance_sampling(
                x1,
                x2,
                coords,
                ds_num=self.ds_num,
                slide_id=current_slide_id,
            )
            results_dict.update(
                {
                    "sampled_indices": sampled_indices,
                    "sampled_weights": sampled_weights,
                    "all_weights": all_weights,
                }
            )

        slide_embedding = self.encode_slide(x1, coords, sampled_weights, patch_size_lv0)
        results_dict["slide_feat"] = slide_embedding

        logits = self.classifier(slide_embedding)
        y_hat = torch.argmax(logits, dim=1)
        y_prob = F.softmax(logits, dim=1)
        return logits, y_hat, y_prob, results_dict

    def relocate(self):
        device = default_device()
        self.to(device)
        self.model.to(device)
        self.model.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "model"):
            self.model.eval()
        return self
