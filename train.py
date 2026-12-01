from __future__ import print_function

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

np = None
pd = None
torch = None
Generic_MIL_Dataset = None
save_pkl = None
device = None


def import_runtime_dependencies():
    global Generic_MIL_Dataset, device, np, pd, save_pkl, torch

    import numpy as _np
    import pandas as _pd
    import torch as _torch

    from datasets.dataset_generic import Generic_MIL_Dataset as _Generic_MIL_Dataset
    from utils.file_utils import save_pkl as _save_pkl
    from utils.utils import device as _device

    np = _np
    pd = _pd
    torch = _torch
    Generic_MIL_Dataset = _Generic_MIL_Dataset
    save_pkl = _save_pkl
    device = _device
    torch.multiprocessing.set_sharing_strategy("file_system")


class TeeOutput:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def parse_args():
    parser = argparse.ArgumentParser(description="PathSculpt TITAN/PRISM training")
    parser.add_argument("--data_root_dir", type=str, default=None)
    parser.add_argument("--data_root_dir2", type=str, default=None)
    parser.add_argument("--external_data_root_dir", type=str, default=None)
    parser.add_argument("--external_data_root_dir2", type=str, default=None)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--label_frac", type=float, default=1.0)
    parser.add_argument("--label_num", type=int, default=0)
    parser.add_argument("--train_frac", type=float, default=1.0)
    parser.add_argument("--reg", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--k_start", type=int, default=-1)
    parser.add_argument("--k_end", type=int, default=-1)
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--split_dir", type=str, default=None)
    parser.add_argument("--external_split_dir", type=str, default=None)
    parser.add_argument("--log_data", action="store_true", default=False)
    parser.add_argument("--testing", action="store_true", default=False)
    parser.add_argument("--early_stopping", action="store_true", default=False)
    parser.add_argument("--opt", type=str, choices=["adamw", "adam", "sgd"], default="adam")
    parser.add_argument("--drop_out", action="store_true", default=False)
    parser.add_argument("--bag_loss", type=str, choices=["ce"], default="ce")
    parser.add_argument("--model_type", type=str, choices=["pathsculpt_titan", "pathsculpt_prism"], required=True)
    parser.add_argument("--exp_code", type=str, required=True)
    parser.add_argument("--weighted_sample", action="store_true", default=False)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--test_name", type=str, required=True)
    parser.add_argument("--split_suffix_all", type=str, default=None)
    parser.add_argument("--save_ckpt", action="store_true", default=False)
    parser.add_argument("--save_features", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--encoder_name", type=str, default=None, help="Optional Hugging Face model id or local path.")
    parser.add_argument(
        "--encoder_revision",
        type=str,
        default=None,
        help="Hugging Face revision of the slide encoder (default: the revision KTM was validated on).",
    )
    parser.add_argument("--conch_model_name", type=str, default="conch_ViT-B-16")
    parser.add_argument("--conch_checkpoint", type=str, default=None, help="Optional local CONCH checkpoint path.")
    parser.add_argument("--concepts_path", type=str, required=True)
    parser.add_argument("--len_learnable_prompt", type=int, default=4, help="Learnable prompt tokens per description.")
    parser.add_argument("--w_prompt", type=float, default=1.0, help="Weight of the AdaSP prompt loss.")

    # Knowledge-anchored importance sampling (KIS)
    parser.add_argument(
        "--candidate_num",
        type=int,
        default=2048,
        help="Evenly spaced candidate patches scored by KIS (0 = score every patch).",
    )
    parser.add_argument("--ds_num", type=int, default=256, help="Patches selected by KIS for the slide encoder.")
    parser.add_argument("--is_temp", type=float, default=1.0, help="Sampling temperature: softmax(S^I / is_temp).")
    parser.add_argument(
        "--sim_weights",
        type=float,
        nargs=2,
        default=[0.5, 0.5],
        metavar=("CELL", "TISSUE"),
        help="Cell- and tissue-level weights of the task-relevance score (TRS).",
    )
    parser.add_argument(
        "--lda_weights",
        type=float,
        nargs=2,
        default=[0.5, 0.5],
        metavar=("CELL", "TISSUE"),
        help="Cell- and tissue-level weights of the task-discriminability score (TDS).",
    )
    parser.add_argument(
        "--wavg_w_lda",
        type=float,
        default=0.2,
        help="Weight of TDS in S^I, i.e. 1 - alpha (default alpha = 0.8).",
    )

    # Knowledge-guided token merging (KTM)
    parser.add_argument("--tome", action=argparse.BooleanOptionalAction, default=True, help="Enable KTM.")
    parser.add_argument("--tome_ratio", type=float, default=0.2, help="Token merge ratio r_m per layer.")
    parser.add_argument("--feat_dim", type=int, default=None)
    return parser.parse_args()


def main(args, dataset, external_dataset):
    log_file_path = os.path.join(args.results_dir, "training_log.log")
    log_file = open(log_file_path, "w")
    original_stdout = sys.stdout
    sys.stdout = TeeOutput(original_stdout, log_file)

    try:
        print(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Log file: {log_file_path}")
        print("=" * 80)

        start = 0 if args.k_start == -1 else args.k_start
        end = args.k if args.k_end == -1 else args.k_end
        folds = np.arange(start, end)

        from utils.core_utils_classification import train

        all_test_bacc = []
        all_test_kappa = []
        all_test_f1 = []
        all_test_auroc = []

        for fold_pos, fold in enumerate(folds):
            seed_torch(int(args.seed + fold))
            split_csv_path = os.path.join(args.split_dir, f"splits_{fold}.csv")
            external_split_csv_path = os.path.join(args.external_split_dir or args.split_dir, f"splits_{fold}.csv")

            datasets = dataset.return_splits(from_id=False, csv_path=split_csv_path)
            test_dataset = external_dataset.return_split(csv_path=external_split_csv_path, split_key="test")
            results_test, eval_metrics_test = train(datasets, test_dataset, fold, args)

            all_test_bacc.append(round(eval_metrics_test.get("/bacc", 0), 3))
            all_test_kappa.append(round(eval_metrics_test.get("/kappa", 0), 3))
            all_test_f1.append(round(eval_metrics_test.get("/weighted_f1", 0), 3))
            all_test_auroc.append(round(eval_metrics_test.get("/auroc", 0), 3))

            save_pkl(os.path.join(args.results_dir, f"split_{fold}_results_test.pkl"), results_test)
            save_summary(
                args,
                folds[: fold_pos + 1].tolist(),
                all_test_bacc,
                all_test_kappa,
                all_test_f1,
                all_test_auroc,
                is_final=fold == folds[-1],
            )

        print("=" * 80)
        print(f"Training completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"All outputs have been saved to: {log_file_path}")
    finally:
        sys.stdout = original_stdout
        log_file.close()


def save_summary(args, fold_col, all_test_bacc, all_test_kappa, all_test_f1, all_test_auroc, is_final=False):
    columns = {
        "folds": list(fold_col),
        "test_auroc": list(all_test_auroc),
        "test_f1": list(all_test_f1),
        "test_kappa": list(all_test_kappa),
        "test_bacc": list(all_test_bacc),
    }

    if is_final:
        columns["folds"].append("mean")
        for key in [k for k in columns if k != "folds"]:
            columns[key].append(round(float(np.mean(columns[key])), 3))

        columns["folds"].append("std")
        for key in [k for k in columns if k != "folds"]:
            values = columns[key][:-1]
            columns[key].append(round(float(np.std(values)), 3))

    save_name = "summary.csv" if is_final else "summary_partial.csv"
    pd.DataFrame(columns).to_csv(os.path.join(args.results_dir, save_name), index=False)


def seed_torch(seed=7):
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_task_config(args):
    config_path = os.path.join(os.path.dirname(__file__), "scripts", "tasks.json")
    with open(config_path, "r") as f:
        config_data = json.load(f)

    task_configs = config_data["tasks"]
    if args.task not in task_configs:
        raise NotImplementedError(f"Task '{args.task}' not found. Available tasks: {list(task_configs.keys())}")

    config = task_configs[args.task]
    if config.get("task_type", "classification") != "classification":
        raise NotImplementedError("This open-source PathSculpt entry point includes classification tasks only.")

    args.n_classes = config["n_classes"]
    return config


def build_datasets(args, config):
    label_dict = config["label_dict"]

    dataset = Generic_MIL_Dataset(
        csv_path=config["label_path"],
        data_dir=args.data_root_dir,
        data_dir2=args.data_root_dir2,
        shuffle=False,
        seed=args.seed,
        print_info=True,
        label_dict=label_dict,
        patient_strat=False,
        ignore=config.get("ignore", []),
        label_col=config.get("label_col", "label"),
    )

    external_dataset = Generic_MIL_Dataset(
        csv_path=config["external_label_path"],
        data_dir=args.external_data_root_dir,
        data_dir2=args.external_data_root_dir2,
        shuffle=False,
        seed=args.seed,
        print_info=True,
        label_dict=label_dict,
        patient_strat=False,
        ignore=config.get("ignore", []),
        label_col=config.get("label_col", "label"),
    )
    return dataset, external_dataset


def configure_results_and_splits(args):
    args.results_dir = os.path.join(args.results_dir, str(args.exp_code), f"s{args.seed}_{args.test_name}")
    if os.path.exists(args.results_dir):
        if not args.overwrite:
            raise FileExistsError(f"Results directory exists: {args.results_dir}. Pass --overwrite to replace it.")
        shutil.rmtree(args.results_dir)
    os.makedirs(args.results_dir)

    if args.split_dir is None:
        args.split_dir = os.path.join("site_splits", args.split_suffix_all or args.task)
    if args.external_split_dir is None:
        args.external_split_dir = args.split_dir

    print("split_dir: ", args.split_dir)
    print("external_split_dir: ", args.external_split_dir)
    if not os.path.isdir(args.split_dir):
        raise FileNotFoundError(f"Split directory not found: {args.split_dir}")
    if not os.path.isdir(args.external_split_dir):
        raise FileNotFoundError(f"External split directory not found: {args.external_split_dir}")


def print_settings(args):
    settings = {
        "num_splits": args.k,
        "k_start": args.k_start,
        "k_end": args.k_end,
        "task": args.task,
        "max_epochs": args.max_epochs,
        "results_dir": args.results_dir,
        "lr": args.lr,
        "experiment": args.exp_code,
        "seed": args.seed,
        "model_type": args.model_type,
        "weighted_sample": args.weighted_sample,
        "opt": args.opt,
        "weight_prompt": args.w_prompt,
        "candidate_num": args.candidate_num,
        "ds_num": args.ds_num,
        "is_temp": args.is_temp,
        "sim_weights": args.sim_weights,
        "lda_weights": args.lda_weights,
        "wavg_w_lda": args.wavg_w_lda,
        "tome": args.tome,
        "tome_ratio": args.tome_ratio,
        "text_ctx": args.len_learnable_prompt,
        "feat_dim": args.feat_dim,
        "concepts_path": args.concepts_path,
        "train_frac": args.train_frac,
        "split_dir": args.split_dir,
        "external_split_dir": args.external_split_dir,
    }
    with open(os.path.join(args.results_dir, f"experiment_{args.exp_code}.txt"), "w") as f:
        print(settings, file=f)

    print("################# Settings ###################")
    for key, val in settings.items():
        print(f"{key}:  {val}")


if __name__ == "__main__":
    args = parse_args()
    import_runtime_dependencies()
    seed_torch(args.seed)
    config = load_task_config(args)
    dataset, external_dataset = build_datasets(args, config)
    configure_results_and_splits(args)
    print_settings(args)
    main(args, dataset, external_dataset)
