from __future__ import print_function, division

import os

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from torch.utils.data import Dataset
import torch

from utils.utils import generate_split, nth


def save_splits(split_datasets, column_keys, filename, boolean_style=False):
    splits = [split_datasets[i].slide_data["slide_id"] for i in range(len(split_datasets))]

    if not boolean_style:
        df = pd.concat(splits, ignore_index=True, axis=1)
        df.columns = column_keys
    else:
        df = pd.concat(splits, ignore_index=True, axis=0)
        one_hot = np.eye(len(split_datasets)).astype(bool)
        bool_array = np.repeat(one_hot, [len(dset) for dset in split_datasets], axis=0)
        df = pd.DataFrame(bool_array, index=df.values.tolist(), columns=column_keys)
    df.to_csv(filename)


class Generic_WSI_Classification_Dataset(Dataset):
    def __init__(
        self,
        csv_path,
        shuffle=False,
        seed=7,
        print_info=True,
        label_dict=None,
        filter_dict=None,
        ignore=None,
        patient_strat=False,
        label_col=None,
        patient_voting="max",
        output_slide_ids=False,
        sites=None,
    ):
        self.label_dict = label_dict or {}
        self.seed = seed
        self.print_info = print_info
        self.patient_strat = patient_strat
        self.train_ids, self.val_ids, self.test_ids = (None, None, None)
        self.data_dir = None
        self.data_dir2 = None
        self.output_slide_ids = output_slide_ids
        self.label_col = label_col or "label"

        slide_data = pd.read_csv(csv_path) if isinstance(csv_path, str) else csv_path.copy()
        slide_data["slide_id"] = slide_data["slide_id"].astype(str)

        if sites is not None:
            slide_data["site"] = slide_data["case_id"].apply(lambda x: str(x[5:7]))
            slide_data = slide_data[slide_data["site"].isin(sites)]

        slide_data = self.filter_df(slide_data, filter_dict or {})
        ignore = ignore or []
        if isinstance(self.label_col, list):
            slide_data = self.df_prep_multi(slide_data, self.label_dict, ignore, self.label_col)
            self.num_classes = [len(set(self.label_dict[i].values())) for i in range(len(self.label_col))]
        else:
            slide_data = self.df_prep(slide_data, self.label_dict, ignore, self.label_col)
            self.num_classes = len(set(self.label_dict.values()))

        if shuffle:
            slide_data = slide_data.sample(frac=1, random_state=seed).reset_index(drop=True)

        self.slide_data = slide_data.reset_index(drop=True)
        if isinstance(self.label_col, list):
            self.patient_data_prep_multi(patient_voting)
            self.cls_ids_prep_multi()
        else:
            self.patient_data_prep(patient_voting)
            self.cls_ids_prep()

        if print_info:
            self.summarize()

    def cls_ids_prep(self):
        self.patient_cls_ids = [[] for _ in range(self.num_classes)]
        self.slide_cls_ids = [[] for _ in range(self.num_classes)]
        for i in range(self.num_classes):
            self.patient_cls_ids[i] = np.where(self.patient_data["label"] == i)[0]
            self.slide_cls_ids[i] = np.where(self.slide_data["label"] == i)[0]

    def cls_ids_prep_multi(self):
        self.patient_cls_ids = [[[] for _ in range(self.num_classes[i])] for i in range(len(self.label_col))]
        self.slide_cls_ids = [[[] for _ in range(self.num_classes[i])] for i in range(len(self.label_col))]
        for i, label_col in enumerate(self.label_col):
            for j in range(self.num_classes[i]):
                self.patient_cls_ids[i][j] = np.where(self.patient_data[label_col] == j)[0]
                self.slide_cls_ids[i][j] = np.where(self.slide_data[label_col] == j)[0]

    def patient_data_prep(self, patient_voting="max"):
        if "case_id" not in self.slide_data:
            self.slide_data["case_id"] = self.slide_data["slide_id"]

        patients = np.unique(np.array(self.slide_data["case_id"]))
        patient_labels = []
        for patient in patients:
            locations = self.slide_data[self.slide_data["case_id"] == patient].index.tolist()
            label = self.slide_data["label"][locations].values
            if patient_voting == "max":
                patient_labels.append(label.max())
            elif patient_voting == "maj":
                patient_labels.append(stats.mode(label, keepdims=False)[0])
            else:
                raise NotImplementedError
        self.patient_data = {"case_id": patients, "label": np.array(patient_labels)}

    def patient_data_prep_multi(self, patient_voting="max"):
        if "case_id" not in self.slide_data:
            self.slide_data["case_id"] = self.slide_data["slide_id"]

        patients = np.unique(np.array(self.slide_data["case_id"]))
        self.patient_data = {"case_id": patients}
        for label_col in self.label_col:
            patient_labels = []
            for patient in patients:
                locations = self.slide_data[self.slide_data["case_id"] == patient].index.tolist()
                labels = self.slide_data[label_col][locations].values
                if patient_voting == "max":
                    patient_labels.append(labels.max())
                elif patient_voting == "maj":
                    patient_labels.append(stats.mode(labels, keepdims=False)[0])
                else:
                    raise NotImplementedError
            self.patient_data[label_col] = np.array(patient_labels)

    @staticmethod
    def _label_key(value):
        """Label value as a lookup key: 0, 0.0 and "0" all map to "0"."""
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value)

    @staticmethod
    def df_prep(data, label_dict, ignore, label_col):
        if label_col != "label":
            data["label"] = data[label_col].copy()

        # label_dict keys may be strings (from JSON) or ints; match them as strings
        lookup = {Generic_WSI_Classification_Dataset._label_key(k): v for k, v in label_dict.items()}
        data = data[~data["label"].isin(ignore)].reset_index(drop=True)
        for i in data.index:
            key = Generic_WSI_Classification_Dataset._label_key(data.loc[i, "label"])
            data.at[i, "label"] = lookup[key]
        return data

    @staticmethod
    def df_prep_multi(data, label_dict, ignore, label_col):
        for i, col in enumerate(label_col):
            data[col] = data[col].copy()
            data = data[~data[col].isin(ignore)].reset_index(drop=True)
            lookup = {Generic_WSI_Classification_Dataset._label_key(k): v for k, v in label_dict[i].items()}
            for j in data.index:
                key = Generic_WSI_Classification_Dataset._label_key(data.loc[j, col])
                if key != "Unknown":
                    data.at[j, col] = lookup[key]
        return data

    @staticmethod
    def filter_df(df, filter_dict=None):
        filter_dict = filter_dict or {}
        if not filter_dict:
            return df

        filter_mask = np.full(len(df), True, bool)
        for key, val in filter_dict.items():
            filter_mask = np.logical_and(filter_mask, df[key].isin(val))
        return df[filter_mask]

    def __len__(self):
        return len(self.patient_data["case_id"]) if self.patient_strat else len(self.slide_data)

    def summarize(self):
        print("label column: {}".format(self.label_col))
        print("label dictionary: {}".format(self.label_dict))
        print("number of classes: {}".format(self.num_classes))
        if isinstance(self.label_col, list):
            for col in self.label_col:
                print("slide-level counts for {}: ".format(col), "\n", self.slide_data[col].value_counts(sort=False))
        else:
            print("slide-level counts: ", "\n", self.slide_data["label"].value_counts(sort=False))

    def create_splits(
        self,
        k=3,
        val_num=(25, 25),
        test_num=(40, 40),
        label_frac=1.0,
        label_num=0,
        custom_test_ids=None,
    ):
        settings = {
            "n_splits": k,
            "val_num": val_num,
            "test_num": test_num,
            "label_frac": label_frac,
            "label_num": label_num,
            "seed": self.seed,
            "custom_test_ids": custom_test_ids,
        }
        if self.patient_strat:
            settings.update({"cls_ids": self.patient_cls_ids, "samples": len(self.patient_data["case_id"])})
        else:
            settings.update({"cls_ids": self.slide_cls_ids, "samples": len(self.slide_data)})
        self.split_gen = generate_split(**settings)

    def set_splits(self, start_from=None):
        ids = nth(self.split_gen, start_from) if start_from else next(self.split_gen)
        if self.patient_strat:
            slide_ids = [[] for _ in range(len(ids))]
            for split in range(len(ids)):
                for idx in ids[split]:
                    case_id = self.patient_data["case_id"][idx]
                    slide_indices = self.slide_data[self.slide_data["case_id"] == case_id].index.tolist()
                    slide_ids[split].extend(slide_indices)
            self.train_ids, self.val_ids, self.test_ids = slide_ids[0], slide_ids[1], slide_ids[2]
        else:
            self.train_ids, self.val_ids, self.test_ids = ids

    def get_split_from_df(self, all_splits, split_key="train"):
        split = all_splits[split_key].dropna().reset_index(drop=True)
        if len(split) == 0:
            return None
        mask = self.slide_data["slide_id"].isin(split.tolist())
        df_slice = self.slide_data[mask].reset_index(drop=True)
        return Generic_Split(
            df_slice,
            data_dir=self.data_dir,
            data_dir2=self.data_dir2,
            num_classes=self.num_classes,
            label_col=self.label_col,
        )

    def return_splits(self, from_id=True, csv_path=None):
        if from_id:
            train_data = self.slide_data.loc[self.train_ids].reset_index(drop=True)
            val_data = self.slide_data.loc[self.val_ids].reset_index(drop=True)
            return (
                Generic_Split(train_data, self.data_dir, self.data_dir2, self.num_classes, self.label_col),
                Generic_Split(val_data, self.data_dir, self.data_dir2, self.num_classes, self.label_col),
            )

        assert csv_path
        all_splits = pd.read_csv(csv_path, dtype=self.slide_data["slide_id"].dtype)
        train_split = self.get_split_from_df(all_splits, "train")
        val_split = self.get_split_from_df(all_splits, "val")
        return [train_split, val_split]

    def return_split(self, csv_path, split_key):
        all_splits = pd.read_csv(csv_path, dtype=self.slide_data["slide_id"].dtype)
        return self.get_split_from_df(all_splits, split_key)

    def getlabel(self, ids, task=None):
        if task is None:
            return self.slide_data["label"][ids]
        return self.slide_data[self.label_col[task]][ids]

    def __getitem__(self, idx):
        return None


class Generic_MIL_Dataset(Generic_WSI_Classification_Dataset):
    def __init__(self, data_dir, data_dir2, **kwargs):
        super(Generic_MIL_Dataset, self).__init__(**kwargs)
        self.data_dir = data_dir
        self.data_dir2 = data_dir2 if isinstance(data_dir2, list) else [data_dir2] if data_dir2 else []

    def __getitem__(self, idx):
        slide_id = self.slide_data["slide_id"][idx]
        if isinstance(self.label_col, list):
            label = [self.slide_data[self.label_col[i]][idx] for i in range(len(self.label_col))]
            label = [-1 if pd.isna(l) or l == "Unknown" else l for l in label]
        else:
            label = self.slide_data["label"][idx]

        data_dir = self.data_dir[self.slide_data["source"][idx]] if isinstance(self.data_dir, dict) else self.data_dir
        full_path = os.path.join(data_dir, "{}.h5".format(slide_id))

        with h5py.File(full_path, "r") as file:
            features = torch.from_numpy(file["features"][:]).float()
            coords1 = file["coords"][:]
            patch_size_lv0 = file["coords"].attrs.get("patch_size_level0", np.int64(512))

        features2_list = []
        coords = None
        for dir2 in self.data_dir2:
            feature_dir = dir2[self.slide_data["source"][idx]] if isinstance(dir2, dict) else dir2
            full_path2 = os.path.join(feature_dir, "{}.h5".format(slide_id))
            with h5py.File(full_path2, "r") as file2:
                features2_list.append(torch.from_numpy(file2["features"][:]).float())
                if coords is None:
                    coords = file2["coords"][:]

        if not features2_list:
            raise ValueError("data_dir2 must contain at least one secondary feature directory.")

        if coords is not None and len(features) != len(coords):
            coords1_to_idx = {tuple(c): i for i, c in enumerate(coords1)}
            matched_indices_x1 = []
            matched_indices_x2 = []
            for i, c in enumerate(coords):
                key = tuple(c)
                if key in coords1_to_idx:
                    matched_indices_x1.append(coords1_to_idx[key])
                    matched_indices_x2.append(i)

            if matched_indices_x1:
                matched_indices_x1 = torch.tensor(matched_indices_x1, dtype=torch.long)
                matched_indices_x2 = torch.tensor(matched_indices_x2, dtype=torch.long)
                features = features[matched_indices_x1]
                features2_list = [f[matched_indices_x2] for f in features2_list]
                coords = coords[matched_indices_x2.numpy()]
            else:
                print(
                    f"Warning: no matching coords found for slide {slide_id}. "
                    f"x1 features: {len(features)}, x2 coords: {len(coords)}"
                )
                coords = coords1

        features2 = features2_list[0] if len(features2_list) == 1 else torch.cat(features2_list, dim=-1)
        return features, features2, label, slide_id, coords, patch_size_lv0


class Generic_Split(Generic_MIL_Dataset):
    def __init__(self, slide_data, data_dir=None, data_dir2=None, num_classes=2, label_col=None, train_frac=1.0, seed=1):
        self.data_dir = data_dir
        self.data_dir2 = data_dir2 if isinstance(data_dir2, list) else [data_dir2] if data_dir2 else []
        self.label_col = label_col
        self.num_classes = num_classes[0] if isinstance(num_classes, list) else num_classes

        slide_data = self._filter_existing_files(slide_data)
        if train_frac < 1.0:
            slide_data = self._stratified_subsample(slide_data, train_frac, num_classes, seed)
        self.slide_data = slide_data.reset_index(drop=True)

        if isinstance(num_classes, list):
            self.slide_cls_ids = [[] for _ in range(len(self.label_col))]
            for i, task in enumerate(self.label_col):
                for j in range(self.num_classes):
                    self.slide_cls_ids[i].append(np.where(self.slide_data[task] == j)[0])
        else:
            self.slide_cls_ids = [[] for _ in range(self.num_classes)]
            for i in range(self.num_classes):
                self.slide_cls_ids[i] = np.where(self.slide_data["label"] == i)[0]

    def __len__(self):
        return len(self.slide_data)

    def _stratified_subsample(self, slide_data, frac, num_classes, seed):
        np.random.seed(seed)
        sampled_indices = []
        label_col = self.label_col[0] if isinstance(num_classes, list) else "label"
        labels = slide_data[label_col].dropna().unique()

        for cls in labels:
            cls_indices = slide_data[slide_data[label_col] == cls].index.tolist()
            if cls_indices:
                n_samples = max(1, int(len(cls_indices) * frac))
                sampled = np.random.choice(cls_indices, size=min(n_samples, len(cls_indices)), replace=False)
                sampled_indices.extend(sampled)

        print(f"[Dataset] Subsampled training data: {len(sampled_indices)}/{len(slide_data)} ({frac * 100:.1f}%)")
        return slide_data.loc[sampled_indices].reset_index(drop=True)

    def _filter_existing_files(self, slide_data):
        valid_indices = []
        missing_files = []

        for idx in range(len(slide_data)):
            slide_id = slide_data["slide_id"].iloc[idx]
            file_exists = True

            if self.data_dir is not None:
                data_dir = self.data_dir[slide_data["source"].iloc[idx]] if isinstance(self.data_dir, dict) else self.data_dir
                full_path = os.path.join(data_dir, "{}.h5".format(slide_id))
                if not os.path.exists(full_path):
                    file_exists = False
                    missing_files.append(full_path)

            if file_exists:
                for dir2 in self.data_dir2:
                    feature_dir = dir2[slide_data["source"].iloc[idx]] if isinstance(dir2, dict) else dir2
                    full_path2 = os.path.join(feature_dir, "{}.h5".format(slide_id))
                    if not os.path.exists(full_path2):
                        file_exists = False
                        missing_files.append(full_path2)
                        break

            if file_exists:
                valid_indices.append(idx)

        if len(valid_indices) != len(slide_data):
            print(
                f"[Dataset] Filtered {len(slide_data) - len(valid_indices)} slides with missing feature files. "
                f"Remaining: {len(valid_indices)}/{len(slide_data)}"
            )
            for missing in missing_files[:5]:
                print(f"  Missing: {missing}")
            if len(missing_files) > 5:
                print(f"  ... and {len(missing_files) - 5} more missing files")

        return slide_data.iloc[valid_indices].reset_index(drop=True)
