import collections
import math
from itertools import islice
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    roc_auc_score,
)
from torch.utils.data import (
    DataLoader,
    RandomSampler,
    Sampler,
    SequentialSampler,
    WeightedRandomSampler,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SubsetSequentialSampler(Sampler):
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def collate_MIL(batch):
    img = torch.cat([item[0] for item in batch], dim=0)
    img2 = torch.cat([item[1] for item in batch], dim=0)

    if isinstance(batch[0][2], list):
        label = torch.LongTensor([item[2][i] for item in batch for i in range(len(item[2]))])
    else:
        label = torch.LongTensor([item[2] for item in batch])

    slide_id = [item[3] for item in batch]
    coords = torch.from_numpy(np.vstack([item[4] for item in batch]))
    patch_size_lv0 = np.vstack([np.int64(item[5]) for item in batch])
    return [img, img2, label, slide_id, coords, patch_size_lv0]


def get_split_loader(split_dataset, training=False, testing=False, weighted=False, task=None):
    kwargs = {"num_workers": 4, "pin_memory": False} if device.type == "cuda" else {}

    if testing:
        n_samples = max(1, int(len(split_dataset) * 0.1))
        ids = np.random.choice(np.arange(len(split_dataset)), n_samples, replace=False)
        sampler = SubsetSequentialSampler(ids)
    elif training:
        if weighted:
            weights = make_weights_for_balanced_classes_split(split_dataset, task)
            sampler = WeightedRandomSampler(weights, len(weights))
        else:
            sampler = RandomSampler(split_dataset)
    else:
        sampler = SequentialSampler(split_dataset)

    return DataLoader(split_dataset, batch_size=1, sampler=sampler, collate_fn=collate_MIL, **kwargs)


def get_optim(model, args):
    params = filter(lambda p: p.requires_grad, model.parameters())
    if args.opt == "adamw":
        return optim.AdamW(params, lr=args.lr, weight_decay=args.reg)
    if args.opt == "adam":
        return optim.Adam(params, lr=args.lr, weight_decay=args.reg)
    if args.opt == "sgd":
        return optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.reg)
    raise NotImplementedError(f"Unsupported optimizer: {args.opt}")


def generate_split(
    cls_ids,
    val_num,
    test_num,
    samples,
    n_splits=5,
    seed=7,
    label_frac=1.0,
    label_num=0,
    custom_test_ids=None,
):
    indices = np.arange(samples).astype(int)
    if custom_test_ids is not None:
        indices = np.setdiff1d(indices, custom_test_ids)

    np.random.seed(seed)
    for _ in range(n_splits):
        all_val_ids = []
        all_test_ids = []
        sampled_train_ids = []

        if custom_test_ids is not None:
            all_test_ids.extend(custom_test_ids)

        for c in range(len(val_num)):
            possible_indices = np.intersect1d(cls_ids[c], indices)
            val_ids = np.random.choice(possible_indices, val_num[c], replace=False)
            remaining_ids = np.setdiff1d(possible_indices, val_ids)
            all_val_ids.extend(val_ids)

            if custom_test_ids is None:
                test_ids = np.random.choice(remaining_ids, test_num[c], replace=False)
                remaining_ids = np.setdiff1d(remaining_ids, test_ids)
                all_test_ids.extend(test_ids)

            if label_num == 0:
                sample_num = len(remaining_ids) if label_frac == 1 else math.ceil(len(remaining_ids) * label_frac)
                sampled_train_ids.extend(remaining_ids[np.arange(sample_num)])
            else:
                slice_ids = np.random.choice(len(remaining_ids), label_num, replace=False)
                sampled_train_ids.extend(remaining_ids[slice_ids])

        yield sampled_train_ids, all_val_ids, all_test_ids


def nth(iterator, n, default=None):
    if n is None:
        return collections.deque(iterator, maxlen=0)
    return next(islice(iterator, n, None), default)


def calculate_error(Y_hat, Y):
    return 1.0 - Y_hat.float().eq(Y.float()).float().mean().item()


def make_weights_for_balanced_classes_split(dataset, task=None):
    n_samples = float(len(dataset))
    if task is None:
        weight_per_class = [n_samples / len(dataset.slide_cls_ids[c]) for c in range(len(dataset.slide_cls_ids))]
    else:
        weight_per_class = [
            n_samples / len(dataset.slide_cls_ids[task][c]) for c in range(len(dataset.slide_cls_ids[task]))
        ]

    weight = [0] * int(n_samples)
    for idx in range(len(dataset)):
        label = dataset.getlabel(idx, task)
        weight[idx] = 0 if label != label else weight_per_class[int(label)]
    return torch.DoubleTensor(weight)


def get_eval_metrics(
    targets_all: Union[List[int], np.ndarray],
    preds_all: Union[List[int], np.ndarray],
    probs_all: Optional[Union[List[float], np.ndarray]] = None,
    unique_classes: Optional[List[int]] = None,
    prefix: str = "",
    roc_kwargs: Dict[str, Any] = {},
) -> Dict[str, Any]:
    unique_classes = unique_classes if unique_classes is not None else np.unique(targets_all)
    n_model_classes = np.asarray(probs_all).shape[1] if probs_all is not None else len(unique_classes)
    cls_rep = classification_report(
        targets_all,
        preds_all,
        output_dict=True,
        zero_division=0,
        labels=unique_classes,
    )

    eval_metrics = {
        f"{prefix}/bacc": balanced_accuracy_score(targets_all, preds_all) if len(targets_all) > 1 else 0,
        # quadratic-weighted for binary tasks (identical to unweighted there); unweighted for
        # K > 2, where the classes are nominal and a distance between them is not meaningful
        f"{prefix}/kappa": cohen_kappa_score(
            targets_all,
            preds_all,
            weights="quadratic" if n_model_classes <= 2 else None,
        ),
        f"{prefix}/weighted_f1": cls_rep["weighted avg"]["f1-score"],
    }

    if probs_all is not None and len(np.unique(targets_all)) > 1:
        if len(unique_classes) == 2:
            eval_metrics[f"{prefix}/auroc"] = roc_auc_score(
                targets_all,
                probs_all[:, 1],
                labels=unique_classes,
                **roc_kwargs,
            )
        else:
            eval_metrics[f"{prefix}/auroc"] = roc_auc_score(
                targets_all,
                probs_all,
                multi_class="ovr",
                labels=unique_classes,
                **roc_kwargs,
            )

    return eval_metrics
