import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import auc as calc_auc
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

from datasets.dataset_generic import Generic_Split
from models.pathsculpt_prism import PATHSCULPT_PRISM
from models.pathsculpt_titan import PATHSCULPT_TITAN
from utils.utils import calculate_error, get_eval_metrics, get_optim, get_split_loader


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AccuracyLogger:
    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.data = [{"count": 0, "correct": 0} for _ in range(n_classes)]

    def log(self, y_hat, y):
        y_hat = int(y_hat.detach().cpu().item() if torch.is_tensor(y_hat) else y_hat)
        y = int(y.detach().cpu().item() if torch.is_tensor(y) else y)
        self.data[y]["count"] += 1
        self.data[y]["correct"] += y_hat == y

    def get_summary(self, c):
        count = self.data[c]["count"]
        correct = self.data[c]["correct"]
        acc = None if count == 0 else float(correct) / count
        return acc, correct, count


class EarlyStopping:
    def __init__(self, patience=5, stop_epoch=50, start_epoch=2, verbose=False):
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.start_epoch = start_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, epoch, val_loss, model, ckpt_name="checkpoint.pt"):
        if epoch < self.start_epoch:
            return

        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
        elif score < self.best_score:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience or epoch > self.stop_epoch:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
            self.counter = 0
            if epoch > self.stop_epoch:
                self.early_stop = True

    def save_checkpoint(self, val_loss, model, ckpt_name):
        if self.verbose:
            print(f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model.")
        torch.save(model.state_dict(), ckpt_name)
        self.val_loss_min = val_loss


def train(datasets, test_dataset, cur, args):
    print(f"\n------------- Training Fold {cur}! -------------")
    writer_dir = os.path.join(args.results_dir, str(cur))
    os.makedirs(writer_dir, exist_ok=True)

    if args.log_data:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(writer_dir, flush_secs=15)
    else:
        writer = None

    train_split, val_split = datasets
    if args.train_frac < 1.0:
        train_split = Generic_Split(
            train_split.slide_data,
            data_dir=train_split.data_dir,
            data_dir2=train_split.data_dir2,
            num_classes=train_split.num_classes,
            label_col=train_split.label_col,
            train_frac=args.train_frac,
            seed=args.seed + cur,
        )

    print(f"Training on {len(train_split)} samples")
    print(f"Validating on {len(val_split)} samples")
    print(f"Testing on {len(test_dataset)} external samples")

    if args.bag_loss != "ce":
        raise NotImplementedError("This release currently supports --bag_loss ce.")
    loss_fn = nn.CrossEntropyLoss()

    model = build_model(args)
    if hasattr(model, "relocate"):
        model.relocate()
    else:
        model = model.to(device())

    optimizer = get_optim(model, args)
    train_loader = get_split_loader(train_split, training=True, testing=args.testing, weighted=args.weighted_sample)
    val_loader = get_split_loader(val_split, testing=args.testing)
    test_loader = get_split_loader(test_dataset, testing=args.testing)
    early_stopping = EarlyStopping(patience=5, stop_epoch=args.max_epochs, verbose=True) if args.early_stopping else None

    for epoch in range(args.max_epochs):
        print(f"\nProcessing Epoch {epoch} ...", end=" ")
        time_start = time.perf_counter()
        train_loop_pathsculpt(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn, args)
        stop = validate_pathsculpt(cur, epoch, model, val_loader, args.n_classes, early_stopping, writer, loss_fn, args)
        print(f"Epoch time: {time.perf_counter() - time_start}")
        if stop:
            break

    ckpt_path = os.path.join(args.results_dir, f"s_{cur}_checkpoint.pt")
    if args.early_stopping and os.path.exists(ckpt_path):
        # evaluate the best (lowest validation loss) checkpoint; keep it only with --save_ckpt
        model.load_state_dict(torch.load(ckpt_path, map_location=device()))
        if not args.save_ckpt:
            os.remove(ckpt_path)
    elif args.save_ckpt:
        torch.save(model.state_dict(), ckpt_path)

    results_dict_test, eval_metrics_test = summary_pathsculpt(
        model,
        test_loader,
        args.n_classes,
        args=args,
        cur=cur,
        split_name="test",
    )
    print(f"Test metrics: {eval_metrics_test}")

    if writer is not None:
        writer.close()
    return results_dict_test, eval_metrics_test


def build_model(args):
    if args.feat_dim is None:
        args.feat_dim = 512

    model_dict = {
        "input_dim": args.feat_dim,
        "ds_num": args.ds_num,
        "n_classes": args.n_classes,
        "is_temp": args.is_temp,
        "concepts_path": args.concepts_path,
        "n_ctx": args.len_learnable_prompt,
        "tome": args.tome,
        "tome_ratio": args.tome_ratio,
        "candidate_num": args.candidate_num,
        "sim_weights": tuple(args.sim_weights),
        "lda_weights": tuple(args.lda_weights),
        "wavg_w_lda": args.wavg_w_lda,
        "conch_model_name": args.conch_model_name,
        "conch_checkpoint": args.conch_checkpoint,
    }
    if args.encoder_name is not None:
        model_dict["encoder_name"] = args.encoder_name
    if args.encoder_revision is not None:
        model_dict["encoder_revision"] = args.encoder_revision

    if args.model_type == "pathsculpt_titan":
        return PATHSCULPT_TITAN(**model_dict)
    if args.model_type == "pathsculpt_prism":
        return PATHSCULPT_PRISM(**model_dict)
    raise NotImplementedError(f"Unsupported model_type for this release: {args.model_type}")


def train_loop_pathsculpt(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, args=None):
    model.train()
    acc_logger = AccuracyLogger(n_classes=n_classes)
    train_loss = 0.0
    train_error = 0.0
    train_prompt_loss = 0.0

    print("\n")
    for data, data2, label, slide_id, coords, patch_size_lv0 in loader:
        data = data.to(device(), non_blocking=True)
        data2 = data2.to(device(), non_blocking=True)
        label = label.to(device(), non_blocking=True)
        coords = coords.to(device(), non_blocking=True)
        data[data != data] = 0
        data2[data2 != data2] = 0

        logits, y_hat, y_prob, results_dict = model(
            x1=data,
            x2=data2,
            label=label,
            coords=coords,
            slide_id=slide_id,
            patch_size_lv0=patch_size_lv0,
        )
        synchronize_if_cuda()

        acc_logger.log(y_hat, label)
        loss = loss_fn(logits, label)
        total_loss = loss

        prompt_loss = results_dict.get("prompt_loss")
        if args.w_prompt > 0 and prompt_loss is not None:
            train_prompt_loss += prompt_loss.item()
            total_loss = total_loss + args.w_prompt * prompt_loss

        train_loss += loss.item()
        train_error += calculate_error(y_hat, label)

        total_loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= len(loader)
    train_error /= len(loader)
    train_prompt_loss /= max(1, len(loader))
    print(
        f"Epoch: {epoch}, train_loss: {train_loss:.4f}, "
        f"train_error: {train_error:.4f}, prompt_loss: {train_prompt_loss:.4f}"
    )
    log_class_accuracy("train", acc_logger, n_classes, writer, epoch)


def validate_pathsculpt(cur, epoch, model, loader, n_classes, early_stopping=None, writer=None, loss_fn=None, args=None):
    model.eval()
    acc_logger = AccuracyLogger(n_classes=n_classes)
    val_loss = 0.0
    val_error = 0.0
    prob = np.zeros((len(loader), n_classes))
    labels = np.zeros(len(loader))

    with torch.no_grad():
        for batch_idx, (data, data2, label, slide_id, coords, patch_size_lv0) in enumerate(loader):
            data = data.to(device(), non_blocking=True)
            data2 = data2.to(device(), non_blocking=True)
            label = label.to(device(), non_blocking=True)
            coords = coords.to(device(), non_blocking=True)
            data[data != data] = 0
            data2[data2 != data2] = 0

            logits, y_hat, y_prob, _ = model(
                x1=data,
                x2=data2,
                coords=coords,
                slide_id=slide_id,
                patch_size_lv0=patch_size_lv0,
            )

            acc_logger.log(y_hat, label)
            val_loss += loss_fn(logits, label).item()
            prob[batch_idx] = y_prob.cpu().numpy()
            labels[batch_idx] = label.item()
            val_error += calculate_error(y_hat, label)

    val_error /= len(loader)
    val_loss /= len(loader)
    auc = compute_auc(labels, prob, n_classes)

    if writer:
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/auc", auc, epoch)
        writer.add_scalar("val/error", val_error, epoch)

    print(f"\nVal Set, val_loss: {val_loss:.4f}, val_error: {val_error:.4f}, auc: {auc:.4f}")
    log_class_accuracy("val", acc_logger, n_classes, writer, epoch)

    if early_stopping:
        early_stopping(epoch, val_loss, model, ckpt_name=os.path.join(args.results_dir, f"s_{cur}_checkpoint.pt"))
        if early_stopping.early_stop:
            print("Early stopping")
            return True
    return False


def summary_pathsculpt(model, loader, n_classes, args=None, cur=None, split_name="eval"):
    model.eval()
    all_probs = np.zeros((len(loader), n_classes))
    all_labels = np.zeros(len(loader))
    patient_results = {}

    feature_save_dir = None
    if args is not None and args.save_features:
        fold_str = f"fold_{cur}" if cur is not None else "fold_unknown"
        feature_save_dir = os.path.join(args.results_dir, "features", split_name, fold_str)
        os.makedirs(feature_save_dir, exist_ok=True)
        print(f"Saving features to: {feature_save_dir}")

    for batch_idx, (data, data2, label, slide_id, coords, patch_size_lv0) in enumerate(loader):
        data = data.to(device(), non_blocking=True)
        data2 = data2.to(device(), non_blocking=True)
        label = label.to(device(), non_blocking=True)
        coords = coords.to(device(), non_blocking=True)
        data[data != data] = 0
        data2[data2 != data2] = 0

        with torch.no_grad():
            logits, y_hat, y_prob, results_dict = model(
                x1=data,
                x2=data2,
                coords=coords,
                slide_id=slide_id,
                patch_size_lv0=patch_size_lv0,
            )

        current_slide_id = slide_id[0] if isinstance(slide_id, (list, tuple)) else slide_id
        if feature_save_dir and results_dict is not None:
            save_feature_h5(feature_save_dir, current_slide_id, label, y_hat, results_dict)

        probs = y_prob.cpu().numpy()
        all_probs[batch_idx] = probs
        all_labels[batch_idx] = label.item()
        patient_results[current_slide_id] = {"prob": probs, "label": label.item()}

    all_preds = np.argmax(all_probs, axis=1)
    eval_metrics = get_eval_metrics(all_labels, all_preds, all_probs)
    return patient_results, eval_metrics


def save_feature_h5(feature_save_dir, slide_id, label, y_hat, results_dict):
    h5_path = os.path.join(feature_save_dir, f"{slide_id}.h5")
    with h5py.File(h5_path, "w") as f:
        for key in ["slide_feat", "sampled_indices", "sampled_weights", "all_weights"]:
            value = results_dict.get(key)
            if torch.is_tensor(value):
                f.create_dataset(key, data=value.detach().cpu().numpy(), compression="gzip")
        f.attrs["slide_id"] = slide_id
        f.attrs["label"] = label.item()
        f.attrs["prediction"] = y_hat.item()


def compute_auc(labels, prob, n_classes):
    if len(np.unique(labels)) < 2:
        return 0.0
    if n_classes == 2:
        return roc_auc_score(labels, prob[:, 1])

    aucs = []
    binary_labels = label_binarize(labels, classes=[i for i in range(n_classes)])
    for class_idx in range(n_classes):
        if class_idx in labels:
            fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], prob[:, class_idx])
            aucs.append(calc_auc(fpr, tpr))
        else:
            aucs.append(float("nan"))
    return np.nanmean(np.array(aucs))


def log_class_accuracy(prefix, acc_logger, n_classes, writer=None, epoch=None):
    acc_list = []
    correct_list = []
    count_list = []
    for i in range(n_classes):
        acc, correct, count = acc_logger.get_summary(i)
        acc_list.append(0 if acc is None else acc)
        correct_list.append(correct)
        count_list.append(count)
        print(f"class {i}: acc {acc}, correct {correct}/{count}")
        if writer and acc is not None and epoch is not None:
            writer.add_scalar(f"{prefix}/class_{i}_acc", acc, epoch)
    print(f"Overall: acc {np.mean(acc_list):.4f}, correct {np.sum(correct_list)}/{np.sum(count_list)}")


def synchronize_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
