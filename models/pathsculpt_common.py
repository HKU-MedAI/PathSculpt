import hashlib
import json
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
from transformers import AutoConfig, AutoModel

from models.conch_custom import PromptLearner, TextEncoder


_CONCH_CACHE: Dict[Tuple[str, Optional[str], str], nn.Module] = {}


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


def load_slide_encoder(model_name, config_updates=None):
    if config_updates:
        try:
            config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            config_dict = config.to_dict()
            for section_name, updates in config_updates.items():
                section = config_dict.setdefault(section_name, {})
                if isinstance(section, dict):
                    section.update(updates)
            config = config.__class__.from_dict(config_dict)
            return AutoModel.from_pretrained(model_name, config=config, trust_remote_code=True)
        except Exception as exc:
            print(f"[PathSculpt] Could not apply encoder config updates ({exc}); loading default config.")
    return AutoModel.from_pretrained(model_name, trust_remote_code=True)


class AdaSPLoss:
    """
    Adaptive similarity-preserving loss used to keep learned prompt anchors separated.
    The implementation follows the original PathSculpt experimental code.
    """

    def __init__(self, device, temp=0.04, loss_type="adasp"):
        self.device = torch.device(device)
        self.temp = temp
        self.loss_type = loss_type

    def __call__(self, feats, targets):
        targets = torch.as_tensor(targets, device=self.device)
        feat_q = F.normalize(feats, dim=1)

        bs_size = feat_q.size(0)
        n_id = len(torch.unique(targets))
        n_ins = bs_size // n_id
        scale = 1.0 / self.temp

        sim_qq = torch.matmul(feat_q, feat_q.T)
        sf_sim_qq = sim_qq * scale

        eye = np.eye(n_id)
        ones_col = np.ones((n_ins, 1))
        ones_row = np.ones((1, n_ins))

        right_factor = torch.from_numpy(np.kron(eye, ones_col)).to(self.device, dtype=feat_q.dtype)
        pos_mask = torch.from_numpy(np.kron(eye, ones_col)).to(self.device, dtype=feat_q.dtype)
        left_factor = torch.from_numpy(np.kron(eye, ones_row)).to(self.device, dtype=feat_q.dtype)

        mask_hh = torch.from_numpy(np.kron(eye, -1.0 * np.ones((n_ins, n_ins)))).to(self.device, dtype=feat_q.dtype)
        mask_hh[mask_hh == 0] = 1.0

        id_sim_hh = torch.exp(sf_sim_qq.mul(mask_hh))
        id_sim_hh = left_factor.mm(id_sim_hh.mm(right_factor))

        pos_mask_id = torch.eye(n_id, device=self.device, dtype=feat_q.dtype)
        pos_sim_hh = id_sim_hh.mul(pos_mask_id)
        pos_sim_hh[pos_sim_hh == 0] = 1.0
        pos_sim_hh = 1.0 / pos_sim_hh
        id_sim_hh = id_sim_hh.mul(1 - pos_mask_id) + pos_sim_hh.mul(pos_mask_id)
        id_sim_hh_l1 = F.normalize(id_sim_hh, p=1, dim=1)

        mask_he = torch.from_numpy(np.kron(eye, -1.0 * np.ones((n_ins, n_ins)))).to(self.device, dtype=feat_q.dtype)
        mask_he[mask_he == 0] = 1.0

        id_sim_he = torch.exp(sf_sim_qq.mul(mask_he))
        id_sim_he = id_sim_he.mm(right_factor)

        pos_sim_he = id_sim_he.mul(pos_mask)
        pos_sim_he[pos_sim_he == 0] = 1.0
        pos_sim_he = 1.0 / pos_sim_he
        id_sim_he = id_sim_he.mul(1 - pos_mask) + pos_sim_he.mul(pos_mask)
        id_sim_he = left_factor.mm(id_sim_he)
        id_sim_he_l1 = F.normalize(id_sim_he, p=1, dim=1)

        l_sim = torch.log(torch.diag(id_sim_hh))
        s_sim = torch.log(torch.diag(id_sim_he))

        weight_sim_hh = torch.log(torch.diag(id_sim_hh)).detach() / scale
        weight_sim_he = torch.log(torch.diag(id_sim_he)).detach() / scale
        wt_l = 2 * weight_sim_he.mul(weight_sim_hh) / (weight_sim_hh + weight_sim_he)
        wt_l[weight_sim_hh < 0] = 0
        both_sim = l_sim.mul(wt_l) + s_sim.mul(1 - wt_l)

        adaptive_pos = torch.diag(torch.exp(both_sim))
        adaptive_sim_mat = adaptive_pos.mul(pos_mask_id) + id_sim_he.mul(1 - pos_mask_id)
        adaptive_sim_mat_l1 = F.normalize(adaptive_sim_mat, p=1, dim=1)

        loss_hh = -1 * torch.log(torch.diag(id_sim_hh_l1)).mean()
        loss_he = -1 * torch.log(torch.diag(id_sim_he_l1)).mean()
        loss_adaptive = -1 * torch.log(torch.diag(adaptive_sim_mat_l1)).mean()

        if self.loss_type == "sp-h":
            return loss_hh.mean()
        if self.loss_type == "sp-lh":
            return loss_he.mean()
        return loss_adaptive


class PathSculptBase(nn.Module):
    sim_mix: Sequence[float] = (0.4, 0.3, 0.3)
    lda_mix_weight: float = 0.0

    def __init__(
        self,
        input_dim,
        n_classes,
        classifier_dim,
        ds_num=None,
        is_temp=1.0,
        concepts_path=None,
        n_ctx=0,
        n_flp=0,
        num_patch_prompt=0,
        conch_model_name="conch_ViT-B-16",
        conch_checkpoint=None,
        gumbel_tau=1.0,
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.ds_num = ds_num
        self.is_temp = is_temp
        self.n_ctx = n_ctx
        self.gumbel_tau = gumbel_tau
        self.concepts_path = concepts_path

        self.classifier = nn.Linear(classifier_dim, n_classes)
        self.classifier.weight.data.normal_(mean=0.0, std=0.01)
        self.classifier.bias.data.zero_()

        device = default_device()
        conch_model = load_conch_model(conch_model_name, conch_checkpoint, device=device)
        self._init_concepts(concepts_path, conch_model, n_ctx, n_flp, num_patch_prompt, device)
        self.adasp_loss = AdaSPLoss(device=device, temp=0.04, loss_type="adasp")

    def _init_concepts(self, concepts_path, conch_model, n_ctx, n_flp, num_patch_prompt, device):
        if concepts_path is None:
            raise ValueError("--concepts_path is required for PathSculpt.")

        with open(concepts_path, "r") as f:
            concepts = json.load(f)

        self.cls_prompts = concepts["cls_prompts"]
        self.desc_cell = concepts["desc_cell"]
        self.desc_tissue = concepts["desc_tissue"]
        all_prompts = self.cls_prompts + self.desc_cell + self.desc_tissue

        self.anchor_cls = self._encode_prompt_groups(conch_model, self.cls_prompts, device)
        self.anchor_cell = self._encode_prompt_groups(conch_model, self.desc_cell, device)
        self.anchor_tissue = self._encode_prompt_groups(conch_model, self.desc_tissue, device)

        if n_ctx > 0:
            conch_text = conch_model.text
            self.prompt_learner = nn.ModuleList(
                [
                    PromptLearner(prompt, conch_text, n_ctx, n_flp, num_patch_prompt, is_shared=False)
                    for prompt in all_prompts
                ]
            )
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

    def _prompt_labels(self, prompt_groups, device):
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
        all_tokenized_batch = torch.cat(self.tokenized_prompts, dim=0)
        all_anchors_flat = self.text_encoder(all_prompts_batch, all_tokenized_batch)
        anchor_groups = list(torch.split(all_anchors_flat, sizes, dim=0))

        cls_groups = anchor_groups[: len(self.cls_prompts)]
        cell_start = len(self.cls_prompts)
        cell_groups = anchor_groups[cell_start : cell_start + len(self.desc_cell)]
        tissue_groups = anchor_groups[cell_start + len(self.desc_cell) :]

        device = all_anchors_flat.device
        prompt_loss_cls = self.adasp_loss(torch.cat(cls_groups, dim=0), self._prompt_labels(self.cls_prompts, device))
        prompt_loss_cell = self.adasp_loss(torch.cat(cell_groups, dim=0), self._prompt_labels(self.desc_cell, device))
        prompt_loss_tissue = self.adasp_loss(
            torch.cat(tissue_groups, dim=0),
            self._prompt_labels(self.desc_tissue, device),
        )
        results_dict["prompt_loss"] = (prompt_loss_cls + prompt_loss_cell + prompt_loss_tissue) / 3

        self.anchor_cls = torch.cat(cls_groups, dim=0)
        self.anchor_cell = torch.cat(cell_groups, dim=0)
        self.anchor_tissue = torch.cat(tissue_groups, dim=0)

    def compute_importance_weights(self, patch_features):
        patch_features = F.normalize(patch_features, dim=-1)
        sim_cls = normalize_scores((patch_features @ F.normalize(self.anchor_cls.mean(dim=0, keepdim=True), dim=-1).T).squeeze())
        sim_cell = normalize_scores((patch_features @ F.normalize(self.anchor_cell.mean(dim=0, keepdim=True), dim=-1).T).squeeze())
        sim_tissue = normalize_scores(
            (patch_features @ F.normalize(self.anchor_tissue.mean(dim=0, keepdim=True), dim=-1).T).squeeze()
        )
        sim_weights = normalize_scores(
            self.sim_mix[0] * sim_cls + self.sim_mix[1] * sim_cell + self.sim_mix[2] * sim_tissue
        )

        if self.lda_mix_weight <= 0:
            return normalize_scores(sim_weights)

        lda_cls = normalize_scores(self.compute_lda_weights(patch_features, self.anchor_cls))
        return normalize_scores(sim_weights + self.lda_mix_weight * lda_cls)

    @staticmethod
    def compute_lda_weights(patch_features, anchor_features):
        class_index = int(anchor_features.shape[0]) // 2
        group_a, group_b = anchor_features[:class_index], anchor_features[class_index:]
        axis = F.normalize(group_a.mean(dim=0) - group_b.mean(dim=0), dim=0)
        proj = patch_features @ axis
        weights = torch.abs(proj / (proj.std() + 1e-6))
        return normalize_scores(weights)

    def gumbel_softmax_topk(self, logits, k, tau=1.0, slide_id=None):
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
        if x1.shape[0] > 2048:
            ds_idx = np.linspace(0, x1.shape[0] - 1, 2048, dtype=np.int32)
        else:
            ds_idx = np.arange(x1.shape[0], dtype=np.int32)
        return x1[ds_idx], x2[ds_idx], coords[ds_idx]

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
            raise ValueError("x2 must be provided for PathSculpt importance scoring.")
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
