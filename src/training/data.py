import ast
import json
import logging
import math
import os
import random
import sys
import braceexpand
from dataclasses import dataclass
from multiprocessing import Value
import subprocess as sp
import gc

from .get_shards import get_shards

import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets
import webdataset as wds
try:
    import wids
except (ImportError, ModuleNotFoundError):  # wids currently requires POSIX fcntl
    wids = None
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from webdataset.filters import _shuffle
from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample
try:
    from .repetition_shuffler import RepetitionDistributedSampler
except ImportError:  # optional legacy sampling mode
    RepetitionDistributedSampler = None
from .laconic_data import LaconicCsvDataset

from transformers import BertTokenizer, BioGptTokenizer
import torch.nn.functional as F
import h5py
import numpy as np

# zero-copy access to pandas DataFrame
from .parquet_utils import csvs_to_arrow_file, topk_h5s_to_arrow_file, assist_features_to_arrow_file, ArrowDataset

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from PIL import PngImagePlugin
PngImagePlugin.MAX_TEXT_CHUNK = 10485760
from PIL import Image
Image.MAX_IMAGE_PIXELS = 1000000000 

# a global variable to store the context_length
global_context_length = 128

def set_global_context_length(context_length):
    global global_context_length
    global_context_length = context_length
    

class CsvDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, return_index=False, df=None, suffix=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        if df is None:
            df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ''
        else:
            self.suffix = suffix

        self.df = df
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        if return_index:
            self.indexes = df.index.tolist()
        self.return_index = return_index
        self.transforms = transforms
        self.return_index = return_index
        logging.debug('Done loading data.')
        self.is_biogpt = isinstance(tokenizer, BioGptTokenizer)

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        # images = self.transforms(Image.open(self.suffix+str(self.images[idx])))
        if os.path.exists(self.suffix+str(self.images[idx])):
            im = Image.open(self.suffix+str(self.images[idx]))
        else:
            im = Image.open(self.images[idx])
        images = self.transforms(im)
        if self.is_biogpt:
            texts = self.tokenize([str(self.captions[idx])], return_tensors='pt').input_ids[0]
        else:
            texts = self.tokenize([str(self.captions[idx])])[0]
        if self.return_index:
            return images, texts, self.indexes[idx]
        return images, texts


def read_forbid_img_ids_list(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
    forbid_img_ids_list = [int(line.strip()) for line in lines]
    return forbid_img_ids_list


# load the features from the hdf5 file
def read_features_from_hdf5(hdf5_file_path):
    with h5py.File(hdf5_file_path, 'r') as hdf5_file:
        features = hdf5_file['features'][:]
    return features


class CsvDatasetLaconic(Dataset):
    def __init__(self, 
                # the csv part
                input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, return_index=False, suffix=None,
                # the topk ids part, a h5 with "top_k_indices" as data, shaped (n,k). n is len(img_input_file)
                k=3, topk_ids_filename=None,
                # the images part, a csv with img_key holding the image path
                img_input_filename=None, 
                img_suffix=None,
                stuff=False, laconic_with_caption=False, laconic_gl=False, laconic_global_prob=0.5,
                laconic_weights=None,
                forbid_img_ids_list=None,
                # the rom part
                assist_features_h5_path=None,
                random_select_top_k=None,
                args=None
        ):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ''
        else:
            self.suffix = suffix

        self.df = df
        self.captioned_images = df[img_key].tolist()
        try:
            self.captions = df[caption_key].tolist()
        except KeyError:
            logging.error(f"caption_key '{caption_key}' not found in the dataframe. Available columns: {df.columns.tolist()}")
            raise KeyError(f"caption_key '{caption_key}' not found in the dataframe.")
        if return_index:
            self.indexes = df.index.tolist()
        self.return_index = return_index
        self.transforms = transforms
        self.return_index = return_index
        self.is_biogpt = isinstance(tokenizer, BioGptTokenizer)

        self.tokenize = tokenizer
        self.len_captioned_images = len(self.captioned_images)

        if img_input_filename.startswith('shards:'):
            # implements the shards protocol
            # example: "shards:shards_csv_dir/:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20"
            # or "shards:shards_csv_dir/:all"
            _, shards_csv_dir, shards_idx = img_input_filename.split(':')
            if shards_idx == 'all':
                # scan all the .csv file under shards_csv_dir, sort them to get shards_csv_list
                shards_csv_list = sorted([os.path.join(shards_csv_dir, f) for f in os.listdir(shards_csv_dir) if (f.endswith('.csv') and not f.endswith('total.csv'))])
                logging.info(f"Found {len(shards_csv_list)} shards_csv \".csv\" files in {shards_csv_dir}")
            else:
                shards_csv_name_template = "part_{}.csv" # part_%3d.csv, e.g. part_001.csv
                shards_csv_list = [os.path.join(shards_csv_dir, shards_csv_name_template.format(f"{int(i):03d}")) for i in shards_idx.split(',')]
            # first convert csvs to parquet file
            image_parquet_path = os.path.join(shards_csv_dir, args.image_parquet)
            csvs_to_arrow_file(shards_csv_list, image_parquet_path)
            # create parquet dataset from image_parquet_path
            img_df = ArrowDataset(image_parquet_path)
        else:
            img_df = pd.read_csv(img_input_filename, sep=sep)
        if img_suffix is None:
            self.img_suffix = ''
        else:
            self.img_suffix = img_suffix
        # put img_df to shared memory
        self.img_df = img_df
        self.uncaptioned_images = self.img_df[img_key]
        self.len_uncaptioned_images = len(self.uncaptioned_images)
        self.has_forbid_images = forbid_img_ids_list is not None

        if self.has_forbid_images:
            forbid_img_ids_list = read_forbid_img_ids_list(forbid_img_ids_list) # list
            self.forbid_img_ids_set = set(forbid_img_ids_list)
            # create an tlb to project the query index to the uncaptioned image index with forbid images removed
            self.query_idx_to_uncaptioned_idx = {}
            current_id = 0
            for img_id in range(len(self.uncaptioned_images)):
                if img_id not in self.forbid_img_ids_set:
                    self.query_idx_to_uncaptioned_idx[current_id] = img_id
                    current_id += 1
        else:
            self.query_idx_to_uncaptioned_idx = {i: i for i in range(self.len_uncaptioned_images)}

        # the topk ids part
        self.k = k
        # read the topk ids from the h5 file
        assert topk_ids_filename is not None, "topk_ids_filename must be provided"
        # assert os.path.exists(topk_ids_filename), f"{topk_ids_filename} does not exist"

        self.is_random_select_top_k = random_select_top_k is not None
        self.random_select_top_k = random_select_top_k
        self.use_surrogate_captions = args.surrogate_captions if args is not None else False
        # implements shards protocol for topk ids
        if topk_ids_filename.startswith('shards:'):
            # implements the shards protocol
            # example: "shards:shards_topk_dir/:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20"
            # or "shards:shards_topk_dir/:all"
            _, shards_topk_dir, shards_idx = topk_ids_filename.split(':')
            if shards_idx == 'all':
                # scan all the .csv file under shards_topk_dir, sort them to get shards_topk_list
                shards_topk_list = sorted([os.path.join(shards_topk_dir, f) for f in os.listdir(shards_topk_dir) if f.endswith('.h5')])
                logging.info(f"Found {len(shards_topk_list)} shards_topk \".h5\" files in {shards_topk_dir}")
            else:
                shards_topk_name_template = "part_{}_top_100.h5"
                shards_topk_list = [os.path.join(shards_topk_dir, shards_topk_name_template.format(f"{int(i):03d}")) for i in shards_idx.split(',')]
            # read shards_topk and concatenate them one by one to make topk_ids
            if not shards_topk_list:
                raise ValueError(f"No topk shard files found in {shards_topk_dir}. Please check your shards_topk_dir path and ensure it contains valid .csv or .h5 files.")
            
            topk_parquet_path = os.path.join(shards_topk_dir, args.topk_parquet)
            if self.is_random_select_top_k:
                topk_h5s_to_arrow_file(shards_topk_list, topk_parquet_path, k=self.random_select_top_k)
            else:
                topk_h5s_to_arrow_file(shards_topk_list, topk_parquet_path, k=k)
            topk_ids = ArrowDataset(topk_parquet_path)
        else:
            if self.is_random_select_top_k:
                with h5py.File(topk_ids_filename, 'r') as f:
                    topk_ids = f['top_k_indices'][:, :self.random_select_top_k]
            else:
                with h5py.File(topk_ids_filename, 'r') as f:
                    topk_ids = f['top_k_indices'][:, :k]
        logging.info(f"topk_ids shape: {topk_ids.shape}")
        self.topk_ids = topk_ids
        logging.info('Done loading top-k data.')

        self.stuff = stuff
        self.laconic_with_caption = laconic_with_caption
        if self.laconic_with_caption:
            self.gen_captions = self.img_df[caption_key]
        self.laconic_gl = laconic_gl
        self.laconic_global_prob = laconic_global_prob

        self.laconic_weights = laconic_weights
        if self.laconic_weights is not None:
            assert len(self.laconic_weights) == len(self.uncaptioned_images), \
                f"laconic_weights length {len(self.laconic_weights)} does not match uncaptioned_images length {len(self.uncaptioned_images)}"
            # # check if any weights is bigger than 2 in absolute value, if so, replace them with 0.
            # self.laconic_weights = np.where(np.abs(self.laconic_weights) > 2, 0., self.laconic_weights)
            # check if there is any nan in laconic_weights, if it is replace it with 1e-8
            if np.isnan(self.laconic_weights).any() or np.isinf(self.laconic_weights).any():
                logging.warning("when readed, laconic_weights contains nan or inf, replacing with 0.")
                self.laconic_weights = np.nan_to_num(self.laconic_weights, nan=0.)
                # replace inf with 1e-8
                self.laconic_weights = np.where(np.isinf(self.laconic_weights), 0., self.laconic_weights)
            logging.info(f"laconic weights shape: {self.laconic_weights.shape}")
            self.laconic_weighted = True
        else:
            self.laconic_weighted = False

        # the ROM part.
        self.rom_enabled = assist_features_h5_path is not None
        if self.rom_enabled:
            # implements shards protocol for assist_features
            if assist_features_h5_path.startswith('shards:'):
                # implements the shards protocol
                # example: "shards:shards_assist_features_dir/:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20"
                # or "shards:shards_assist_features_dir/:all"
                _, shards_assist_features_dir, shards_idx = assist_features_h5_path.split(':')
                if shards_idx == 'all':
                    # scan all the .h5 file under shards_assist_features_dir, sort them to get shards_assist_features_list
                    shards_assist_features_list = sorted([os.path.join(shards_assist_features_dir, f) for f in os.listdir(shards_assist_features_dir) if f.endswith('.h5')])
                else:
                    shards_assist_features_name_template = "part_{}.h5" # part_%3d.h5, e.g. part_001.h5
                    shards_assist_features_list = [os.path.join(shards_assist_features_dir, shards_assist_features_name_template.format(f"{int(i):03d}")) for i in shards_idx.split(',')]
                assist_parquet_path = os.path.join(shards_assist_features_dir, args.assist_parquet)
                assist_features_to_arrow_file(shards_assist_features_list, assist_parquet_path)
                self.assist_features = ArrowDataset(assist_parquet_path)
            else:
                self.assist_features = read_features_from_hdf5(assist_features_h5_path)
            logging.info(f"assist_features shape: {self.assist_features.shape}")

        if self.laconic_weighted and self.rom_enabled:
            raise ValueError("laconic_weighted and rom_enabled cannot be True at the same time. Choose one between them, please.")

        # clean up
        # force garbage collection
        gc.collect()

    def __len__(self):
        # return self.len_captioned_images + self.len_uncaptioned_images
        return self.len_captioned_images + len(self.query_idx_to_uncaptioned_idx)

    def __getitem__(self, idx):
        # first check if idx is in the captioned_images, if idx less than len_captioned_images, then it is in captioned_images
        if idx < self.len_captioned_images:
            if os.path.exists(self.suffix+str(self.captioned_images[idx])):
                with Image.open(self.suffix+str(self.captioned_images[idx])) as im:
                    images = self.transforms(im)
            else:
                with Image.open(self.captioned_images[idx]) as im:
                    images = self.transforms(im)
            if self.is_biogpt:
                texts = self.tokenize([str(self.captions[idx])], return_tensors='pt').input_ids[0]
            else:
                texts = self.tokenize([str(self.captions[idx])])[0]
            if self.return_index:
                return images, texts, self.indexes[idx]
            if self.laconic_weighted or self.rom_enabled:
                return images, texts, None, None
            return images, texts, None
        else:
            # first read the image from the uncaptioned_images
            idx = idx - self.len_captioned_images
            # transform the idx to the uncaptioned image index
            idx = self.query_idx_to_uncaptioned_idx[idx]
            # with integer
            idx = int(idx)
            if os.path.exists(self.img_suffix+str(self.uncaptioned_images[idx])):
                with Image.open(self.img_suffix+str(self.uncaptioned_images[idx])) as im:
                    images = self.transforms(im)
            else:
                with Image.open(self.img_suffix+str(self.uncaptioned_images[idx])) as im:
                    images = self.transforms(im)
            # then read the topk ids for the index
            if self.is_random_select_top_k:
                if self.use_surrogate_captions:
                    permuted_ids = np.random.permutation(self.topk_ids[idx])
                    surrogate_captions = "\n".join([str(self.captions[permuted_id]) for permuted_id in permuted_ids])
                else:
                    # randomly select one of the topk_ids in self.random_select_top_k
                    topk_ids = np.random.choice(self.topk_ids[idx], self.k)
            else:
                topk_ids = self.topk_ids[idx]
            # read all the captions by the topk ids
            # return them in a list of captions sequently
            captions = []
            if self.use_surrogate_captions:
                captions.append(surrogate_captions)
            else:
                for i in range(self.k):
                    topk_id = topk_ids[i]
                    caption = self.captions[topk_id]
                    captions.append(str(caption))
            # if self.laconic_gl:
            #     decision = np.random.rand()
            #     if decision > self.laconic_global_prob:
            #         perm = np.arange(len(captions))
            #         caption = " ".join([captions[j] for j in perm])
            #         if self.is_biogpt:
            #             texts = self.tokenize([caption], return_tensors='pt').input_ids[0]
            #         else:
            #             texts = self.tokenize([caption])[0]
            #         if self.laconic_weighted or self.rom_enabled:
            #             return images, texts, None, None
            #         return images, texts, None
            # if self.stuff:
            #     new_captions = []
            #     if self.laconic_with_caption:
            #         # add the original caption to the new captions
            #         captions.append(self.gen_captions[idx])
            #     if self.laconic_gl:
            #         # randomly returns top-k nearest captions, or the token mixture of top-k captions
            #         # perm = np.random.permutation(len(new_captions))
            #         perm = np.arange(len(captions))
            #         caption = " ".join([captions[j] for j in perm])
            #         new_captions.append(caption)
            #         new_captions += captions
            #         decision = np.random.rand()
            #         if decision < self.laconic_global_prob:
            #             # then tokenize all the captions
            #             if self.is_biogpt:
            #                 texts = self.tokenize(new_captions[1:], return_tensors='pt').input_ids
            #             else:
            #                 texts = self.tokenize(new_captions[1:])
            #             return images, None, texts
            #         else:
            #             # for the joined caption, we need to "encode" with the tokenizer, 
            #             # and check if the length is more than self.tokenize.context_length
            #             # if its more, than randomly choose n-k tokens to remove
            #             # if its less, pad 0 to the end
            #             tokens_0 = torch.zeros(self.tokenize.context_length, dtype=torch.long)
            #             code = self.tokenize.encode(new_captions[0])
            #             encode_0 = [self.tokenize.sot_token_id] + code + [self.tokenize.eot_token_id] # it IS a list
            #             if len(encode_0) <= self.tokenize.context_length:
            #                 tokens_0[:len(encode_0)] = torch.tensor(encode_0)
            #             else:
            #                 # randomly choose n_token_to_remove tokens to remove, but the rest maintains original order
            #                 ids_keep = np.random.choice(len(encode_0), self.tokenize.context_length - 2, replace=False)
            #                 ids_keep = np.sort(ids_keep)
            #                 encode_0 = [self.tokenize.sot_token_id] + [encode_0[i] for i in ids_keep] + [self.tokenize.eot_token_id]
            #                 tokens_0[:len(encode_0)] = torch.tensor(encode_0)
            #             return images, tokens_0, None
            #     else:
            #         for i in range(self.k):
            #             # perm = np.random.permutation(len(new_captions))
            #             perm = np.arange(len(captions))
            #             caption = " ".join([captions[j] for j in perm])
            #             new_captions.append(caption)
            #     captions = new_captions
            # then tokenize all the captions
            if self.is_biogpt:
                texts = self.tokenize(captions, return_tensors='pt').input_ids
            else:
                texts = self.tokenize(captions)
            # then return the images and texts
            if self.return_index:
                return images, None, self.indexes[idx]
            # if self.stuff:
            #     return images, texts[0], texts
            # if self.laconic_weighted, then return the weights in the last element
            if self.laconic_weighted:
                weights = self.laconic_weights[idx]
                # to tensor
                weights = torch.tensor(weights, dtype=torch.float32)
                # if tensorized weights contains NaN or inf, replace them with 1e-8
                if torch.isnan(weights).any() or torch.isinf(weights).any():
                    logging.warning("laconic_weights contains NaN or inf after tensor-ify, replacing with 0.")
                    weights = torch.nan_to_num(weights, nan=0.)
                    # replace inf with 1e-8
                    weights = torch.where(torch.isinf(weights), 0., weights)
                return images, None, texts, weights
            if self.rom_enabled:
                # read the features from the hdf5 file
                features = self.assist_features[topk_ids]
                # feature to tensor
                features = torch.tensor(features, dtype=torch.float32)
                return images, None, texts, features
            return images, None, texts


class CollateFnLaconicWeighted:
    def __init__(self, k):
        self.k = k
    
    def __call__(self, batch_len_4):
        # (image, text, nn_texts, weights), where text is None, or nn_texts and weights are None
        # weights: np.array, shape (k,)
        images = []
        captions = []
        captions_in_batch_indices = []
        topk_captions_in_batch_indices = []
        nn_texts = [[] for _ in range(self.k)]
        weights = []
        for i in range(len(batch_len_4)):
            images.append(batch_len_4[i][0])
            if batch_len_4[i][1] is not None:
                captions.append(batch_len_4[i][1])
                captions_in_batch_indices.append(i)
            else:
                topk_captions_in_batch_indices.append(i)
                for j in range(self.k):
                    nn_texts[j].append(batch_len_4[i][2][j])
                # check if batch_len_4[i][3] is None or NaN or inf, if it is, error them and exit
                if batch_len_4[i][3] is None or np.isnan(batch_len_4[i][3]).any() or np.isinf(batch_len_4[i][3]).any():
                    logging.error(f"batch_len_4[{i}][3] is None or NaN or inf, exiting")
                    logging.error(f"batch_len_4[{i}][3]: {batch_len_4[i][3]}")
                    logging.error(f"batch_len_4[{i}][2]: {batch_len_4[i][2]}")
                    logging.error(f"batch_len_4[{i}][0]: {batch_len_4[i][0]}")
                    logging.error(f"batch_len_4[{i}][1]: {batch_len_4[i][1]}")
                    exit(0)
                weights.append(batch_len_4[i][3])
        # stack them to a tensor
        images = torch.stack(images)
        captions = torch.stack(captions)
        for i in range(self.k):
            if len(nn_texts[i]) > 0:
                nn_texts[i] = torch.stack(nn_texts[i])
        captions_in_batch_indices = torch.tensor(captions_in_batch_indices).to(torch.long)
        topk_captions_in_batch_indices = torch.tensor(topk_captions_in_batch_indices).to(torch.long)
        weights = torch.stack(weights)
        return images, captions, captions_in_batch_indices, nn_texts, topk_captions_in_batch_indices, weights


class CollateFnRIVLROM:
    def __init__(self, k):
        self.k = k

    def __call__(self, batch_len_4):
        # (image, text, nn_texts, assist_features), where text is None, or nn_texts and weights are None
        # assist_features: np.array, shape (k, feature_dim)
        images = []
        captions = []
        captions_in_batch_indices = []
        topk_captions_in_batch_indices = []
        nn_texts = [[] for _ in range(self.k)]
        assist_features = []
        for i in range(len(batch_len_4)):
            images.append(batch_len_4[i][0])
            if batch_len_4[i][1] is not None:
                captions.append(batch_len_4[i][1])
                captions_in_batch_indices.append(i)
            else:
                topk_captions_in_batch_indices.append(i)
                for j in range(self.k):
                    nn_texts[j].append(batch_len_4[i][2][j])
                assist_features.append(batch_len_4[i][3])
        # stack them to a tensor
        images = torch.stack(images)
        captions = torch.stack(captions)
        for i in range(self.k):
            if len(nn_texts[i]) > 0:
                nn_texts[i] = torch.stack(nn_texts[i])
        assist_features = torch.stack(assist_features, dim=0)
        captions_in_batch_indices = torch.tensor(captions_in_batch_indices).to(torch.long)
        topk_captions_in_batch_indices = torch.tensor(topk_captions_in_batch_indices).to(torch.long)
        return images, captions, captions_in_batch_indices, nn_texts, topk_captions_in_batch_indices, assist_features


class CollateFnLaconic:
    def __init__(self, k):
        self.k = k
    
    def normal_collate(self, batch_len_3):
        images = []
        captions = []
        captions_in_batch_indices = []
        topk_captions_lists = [[] for _ in range(self.k)]
        topk_captions_in_batch_indices = []
        for i in range(len(batch_len_3)):
            images.append(batch_len_3[i][0])
            if batch_len_3[i][1] is not None:
                captions.append(batch_len_3[i][1])
                captions_in_batch_indices.append(i)
            else:
                topk_captions_in_batch_indices.append(i)
                for j in range(self.k):
                    topk_captions_lists[j].append(batch_len_3[i][2][j])
        # stack them to a tensor
        images = torch.stack(images)
        # if captions is empty, return an empty tensor
        if len(captions) > 0:
            captions = torch.stack(captions)
        else:
            # caption is an empty tensor, with shape (0, topk_captions_lists[0][0].shape[0])
            captions = torch.tensor([], dtype=torch.long).reshape(0, topk_captions_lists[0][0].shape[0])
        for i in range(self.k):
            if len(topk_captions_lists[i]) > 0:
                topk_captions_lists[i] = torch.stack(topk_captions_lists[i])
            # else:
            #     logging.warning(f"topk_captions_lists[{i}] is empty, this may cause error in the future")
        # turn captions_in_batch_indices and topk_captions_in_batch_indices to tensor
        captions_in_batch_indices = torch.tensor(captions_in_batch_indices).to(torch.long)
        topk_captions_in_batch_indices = torch.tensor(topk_captions_in_batch_indices).to(torch.long)
        return images, captions, captions_in_batch_indices, topk_captions_lists, topk_captions_in_batch_indices
    
    def global_local_collate(self, batch_len_4):
        images = []
        captions = []
        captions_in_batch_indices = []
        topk_captions_lists = [[] for _ in range(self.k)]
        topk_captions_in_batch_indices = []
        local_interpolated_captions = []
        for i in range(len(batch_len_4)):
            images.append(batch_len_4[i][0])
            if batch_len_4[i][1] is not None:
                captions.append(batch_len_4[i][1])
                captions_in_batch_indices.append(i)
            else:
                topk_captions_in_batch_indices.append(i)
                for j in range(self.k):
                    topk_captions_lists[j].append(batch_len_4[i][2][j])
                local_interpolated_captions.append(batch_len_4[i][3])
        # stack them to a tensor
        images = torch.stack(images)
        captions = torch.stack(captions)
        for i in range(self.k):
            if len(topk_captions_lists[i]) > 0:
                topk_captions_lists[i] = torch.stack(topk_captions_lists[i])
            # else:
            #     logging.warning(f"topk_captions_lists[{i}] is empty, this may cause error in the future")
        # turn captions_in_batch_indices and topk_captions_in_batch_indices to tensor
        captions_in_batch_indices = torch.tensor(captions_in_batch_indices).to(torch.long)
        topk_captions_in_batch_indices = torch.tensor(topk_captions_in_batch_indices).to(torch.long)
        local_interpolated_captions = torch.stack(local_interpolated_captions)
        return images, captions, captions_in_batch_indices, topk_captions_lists, topk_captions_in_batch_indices, local_interpolated_captions

    def __call__(self, batch):
        return self.normal_collate(batch)
        # if len(batch[0]) == 3:
        #     return self.normal_collate(batch)
        # elif len(batch[0]) == 4:
        #     return self.global_local_collate(batch)
        # else:
        #     raise ValueError(f"batch item length is {len(batch[0])}, but expected 3 or 4")


class JsonDataset(Dataset):
    def __init__(self, input_filename, transforms, tokenizer=None):
        logging.debug(f'Loading json data from {input_filename}.')
        with open(input_filename, 'r') as f:
            data = json.load(f)

        self.dicts = data
        self.captions = list(self.dicts.keys())
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        caption = str(self.captions[idx])
        texts = self.tokenize([caption])[0]
        # random choose an image from the list in the dicts
        pic = np.random.choice(self.dicts[caption])
        with Image.open(str(pic)) as im:
            images = self.transforms(im)
        return images, texts


class CsvDatasetBert(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None, suffix=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        if suffix is None:
            self.suffix = ""
        else:
            self.suffix = suffix

        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        with Image.open(self.suffix+str(self.images[idx])) as im:
            images = self.transforms(im)
        texts = self.tokenize([str(self.captions[idx])], return_tensors='pt', padding=True)['input_ids'][0]
        return images, texts


class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def expand_urls(urls, weights=None):
    if weights is None:
        expanded_urls = wds.shardlists.expand_urls(urls)
        return expanded_urls, None
    if isinstance(urls, str):
        urllist = urls.split("::")
        weights = weights.split('::')
        assert len(weights) == len(urllist),\
            f"Expected the number of data components ({len(urllist)}) and weights({len(weights)}) to match."
        weights = [float(weight) for weight in weights]
        all_urls, all_weights = [], []
        for url, weight in zip(urllist, weights):
            expanded_url = list(braceexpand.braceexpand(url))
            expanded_weights = [weight for _ in expanded_url]
            all_urls.extend(expanded_url)
            all_weights.extend(expanded_weights)
        return all_urls, all_weights
    else:
        all_urls = list(urls)
        return all_urls, weights


def get_dataset_size(shards):
    shards_list, _ = expand_urls(shards)
    dir_path = os.path.dirname(shards_list[0])
    sizes_filename = os.path.join(dir_path, 'sizes.json')
    len_filename = os.path.join(dir_path, '__len__')
    if os.path.exists(sizes_filename):
        sizes = json.load(open(sizes_filename, 'r'))
        total_size = sum([int(sizes[os.path.basename(shard)]) for shard in shards_list])
    elif os.path.exists(len_filename):
        # FIXME this used to be eval(open(...)) but that seemed rather unsafe
        total_size = ast.literal_eval(open(len_filename, 'r').read())
    else:
        total_size = None  # num samples undefined
        # some common dataset sizes (at time of authors last download)
        # CC3M (train): 2905954
        # CC12M: 10968539
        # LAION-400M: 407332084
        # LAION-2B (english): 2170337258
    num_shards = len(shards_list)
    return total_size, num_shards


def get_imagenet(args, preprocess_fns, split):
    assert split in ["train", "val", "v2"]
    is_train = split == "train"
    preprocess_train, preprocess_val = preprocess_fns

    if split == "v2":
        from imagenetv2_pytorch import ImageNetV2Dataset
        dataset = ImageNetV2Dataset(location=args.imagenet_v2, transform=preprocess_val)
    else:
        if is_train:
            data_path = args.imagenet_train
            preprocess_fn = preprocess_train
        else:
            data_path = args.imagenet_val
            preprocess_fn = preprocess_val
        assert data_path

        dataset = datasets.ImageFolder(data_path, transform=preprocess_fn)

    if is_train:
        idxs = np.zeros(len(dataset.targets))
        target_array = np.array(dataset.targets)
        k = 50
        for c in range(1000):
            m = target_array == c
            n = len(idxs[m])
            arr = np.zeros(n)
            arr[:k] = 1
            np.random.shuffle(arr)
            idxs[m] = arr

        idxs = idxs.astype('int')
        sampler = SubsetRandomSampler(np.where(idxs)[0])
    else:
        sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=sampler,
    )

    return DataInfo(dataloader=dataloader, sampler=sampler)


def count_samples(dataloader):
    os.environ["WDS_EPOCH"] = "0"
    n_elements, n_batches = 0, 0
    for images, texts in dataloader:
        n_batches += 1
        n_elements += len(images)
        assert len(images) == len(texts)
    return n_elements, n_batches


def filter_no_caption_or_no_image(sample):
    has_caption = ('txt' in sample)
    has_image = ('png' in sample or 'jpg' in sample or 'jpeg' in sample or 'webp' in sample)
    return has_caption and has_image


def log_and_continue(exn):
    """Call in an exception handler to ignore any exception, issue a warning, and continue."""
    logging.warning(f'Handling webdataset error ({repr(exn)}). Ignoring.')
    return True


def group_by_keys_nothrow(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Return function over iterator that groups key, value pairs into samples.

    :param keys: function that splits the key into key and extension (base_plus_ext)
    :param lcase: convert suffixes to lower case (Default value = True)
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)
        fname, value = filesample["fname"], filesample["data"]
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        # FIXME webdataset version throws if suffix in current_sample, but we have a potential for
        #  this happening in the current LAION400m dataset if a tar ends with same prefix as the next
        #  begins, rare, but can happen since prefix aren't unique across tar files in that dataset
        if current_sample is None or prefix != current_sample["__key__"] or suffix in current_sample:
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample["__url__"])
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_to_samples_nothrow(src, handler=log_and_continue):
    # NOTE this is a re-impl of the webdataset impl with group_by_keys that doesn't throw
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys_nothrow(files, handler=handler)
    return samples


def pytorch_worker_seed(increment=0):
    """get dataloader worker seed from pytorch"""
    worker_info = get_worker_info()
    if worker_info is not None:
        # favour using the seed already created for pytorch dataloader workers if it exists
        seed = worker_info.seed
        if increment:
            # space out seed increments so they can't overlap across workers in different iterations
            seed += increment * max(1, worker_info.num_workers)
        return seed
    # fallback to wds rank based seed
    return wds.utils.pytorch_worker_seed()


_SHARD_SHUFFLE_SIZE = 2000
_SHARD_SHUFFLE_INITIAL = 500
_SAMPLE_SHUFFLE_SIZE = 5000
_SAMPLE_SHUFFLE_INITIAL = 1000


class detshuffle2(wds.PipelineStage):
    def __init__(
            self,
            bufsize=1000,
            initial=100,
            seed=0,
            epoch=-1,
    ):
        self.bufsize = bufsize
        self.initial = initial
        self.seed = seed
        self.epoch = epoch

    def run(self, src):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        rng = random.Random()
        if self.seed < 0:
            # If seed is negative, we use the worker's seed, this will be different across all nodes/workers
            seed = pytorch_worker_seed(epoch)
        else:
            # This seed to be deterministic AND the same across all nodes/workers in each epoch
            seed = self.seed + epoch
        rng.seed(seed)
        return _shuffle(src, self.bufsize, self.initial, rng)


class ResampledShards2(IterableDataset):
    """An iterable dataset yielding a list of urls."""

    def __init__(
        self,
        urls,
        weights=None,
        nshards=sys.maxsize,
        worker_seed=None,
        deterministic=False,
        epoch=-1,
    ):
        """Sample shards from the shard list with replacement.

        :param urls: a list of URLs as a Python list or brace notation string
        """
        super().__init__()
        urls, weights = expand_urls(urls, weights)
        self.urls = urls
        self.weights = weights
        if self.weights is not None:
            assert len(self.urls) == len(self.weights),\
                f"Number of urls {len(self.urls)} and weights {len(self.weights)} should match."
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        """Return an iterator over the shards."""
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        if self.deterministic:
            # reset seed w/ epoch if deterministic
            if self.worker_seed is None:
                # pytorch worker seed should be deterministic due to being init by arg.seed + rank + worker id
                seed = pytorch_worker_seed(epoch)
            else:
                seed = self.worker_seed() + epoch
            self.rng.seed(seed)
        for _ in range(self.nshards):
            if self.weights is None:
                yield dict(url=self.rng.choice(self.urls))
            else:
                yield dict(url=self.rng.choices(self.urls, weights=self.weights, k=1)[0])


def get_wds_dataset(args, preprocess_img, is_train, epoch=0, floor=False, tokenizer=None, return_index=False):
    input_shards = args.train_data if is_train else args.val_data
    assert input_shards is not None
    # if args.train_data is a directory, get all the tar files in the directory
    try:
        if os.path.isdir(input_shards):
            input_shards = get_shards(input_shards)
    except Exception as e:
        pass
    resampled = getattr(args, 'dataset_resampled', False) and is_train

    num_shards = None
    if is_train:
        if args.train_num_samples is not None:
            num_samples = args.train_num_samples
        else:
            num_samples, num_shards = get_dataset_size(input_shards)
            if not num_samples:
                raise RuntimeError(
                    'Currently, the number of dataset samples must be specified for the training dataset. '
                    'Please specify it via `--train-num-samples` if no dataset length info is present.')
    else:
        # Eval will just exhaust the iterator if the size is not specified.
        num_samples = args.val_num_samples or 0 

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc

    if is_train and args.train_data_upsampling_factors is not None:
        assert resampled, "--train_data_upsampling_factors is only supported when sampling with replacement (with --dataset-resampled)."
    
    if resampled:
        pipeline = [ResampledShards2(
            input_shards,
            weights=args.train_data_upsampling_factors,
            deterministic=True,
            epoch=shared_epoch,
        )]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]

    # at this point we have an iterator over all the shards
    if is_train:
        if not resampled:
            pipeline.extend([
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ])
        pipeline.extend([
            # at this point, we have an iterator over the shards assigned to each worker at each node
            tarfile_to_samples_nothrow,  # wds.tarfile_to_samples(handler=log_and_continue),
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
        ])
    else:
        pipeline.extend([
            wds.split_by_worker,
            # at this point, we have an iterator over the shards assigned to each worker
            wds.tarfile_to_samples(handler=log_and_continue),
        ])
    pipeline.extend([
        wds.select(filter_no_caption_or_no_image),
        wds.decode("pilrgb", handler=log_and_continue),
        wds.rename(image="jpg;png;jpeg;webp", text="txt"),
        wds.map_dict(image=preprocess_img, text=lambda text: tokenizer(text)[0]),
        wds.to_tuple("image", "text"),
        wds.batched(args.batch_size, partial=not is_train)
    ])

    dataset = wds.DataPipeline(*pipeline)

    if is_train:
        if not resampled:
            num_shards = num_shards or len(expand_urls(input_shards)[0])
            assert num_shards >= args.workers * args.world_size, 'number of shards must be >= total workers'
        # roll over and repeat a few samples to get same number of full batches on each node
        round_fn = math.floor if floor else math.ceil
        global_batch_size = args.batch_size * args.world_size
        num_batches = round_fn(num_samples / global_batch_size)
        num_workers = max(1, args.workers)
        num_worker_batches = round_fn(num_batches / num_workers)  # per dataloader worker
        num_batches = num_worker_batches * num_workers
        num_samples = num_batches * global_batch_size
        dataset = dataset.with_epoch(num_worker_batches)  # each worker is iterating over this
    else:
        # last batches are partial, eval is done on single (master) node
        num_batches = math.ceil(num_samples / args.batch_size)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )

    # FIXME not clear which approach is better, with_epoch before vs after dataloader?
    # Reference: (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI)
    # if is_train:
    #     # roll over and repeat a few samples to get same number of full batches on each node
    #     global_batch_size = args.batch_size * args.world_size
    #     num_batches = math.ceil(num_samples / global_batch_size)
    #     num_workers = max(1, args.workers)
    #     num_batches = math.ceil(num_batches / num_workers) * num_workers
    #     num_samples = num_batches * global_batch_size
    #     dataloader = dataloader.with_epoch(num_batches)
    # else:
    #     # last batches are partial, eval is done on single (master) node
    #     num_batches = math.ceil(num_samples / args.batch_size)

    # add meta-data to dataloader instance for convenience
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)


def make_dataloader_wids(dataset, batch_size, shuffle=True, num_workers=4, is_dist_sampler=False):
    # sampler = wids.DistributedChunkedSampler(dataset, chunksize=1000, shuffle=shuffle) # no support for DistributedChunkedSampler
    sampler = DistributedSampler(dataset) if is_dist_sampler else None
    dataloader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers
    )
    return dataloader


def get_wids_dataset(args, preprocess_img, is_train, epoch=0, floor=False, tokenizer=None, return_index=False):
    if wids is None:
        raise RuntimeError("dataset-type wids requires a POSIX platform with the wids package")
    input_urls = args.train_data if is_train else args.val_data
    assert input_urls is not None
    # trainset = wids.ShardListDataset(input_urls, cache_dir="./_cache", keep=True)
    # trainset = wids.ShardListDataset(input_urls, localname=(lambda x: os.path.join(args.csv_suffix, x)))
    trainset = wids.ShardListDataset(input_urls, localname=(lambda x: x))
    # print("loaded trainset in get_wids_dataset", input_urls)
    # print("len:", len(trainset))
    # print(trainset)
    # print(trainset[0])
    # print(trainset[1])
    # exit()
    num_shards = len(trainset.shards)
    num_samples = len(trainset)
    assert num_shards >= args.workers * args.world_size, 'number of shards must be >= total workers'

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc

    if is_train and args.train_data_upsampling_factors is not None:
        raise NotImplementedError("train_data_upsampling_factors and resampling is not supported for wids datasets.")
    
    def make_sample(sample):
        # image can be in .jpg;.png;.jpeg;.webp attribute
        # text must in ".txt" attribute
        # if sample not having any of the above, return an empty 2*2 image filled with 0 and transform it
        # similarly, return a tokenized empty string
        image = None
        text = None
        for key in sample:
            if key in ['.jpg', '.png', '.jpeg', '.webp']:
                image = sample[key]
            if key == '.txt':
                text = sample[key]
        if image is None:
            image = Image.new('RGB', (2, 2), (0, 0, 0))
        if text is None:
            text = ''
        image = preprocess_img(image)
        text = tokenizer(text)[0]
        if return_index:
            return image, text, sample['__index__']
        return image, text

    trainset = trainset.add_transform(make_sample)
    global_batch_size = args.batch_size * args.world_size
    num_batches = math.ceil(num_samples / global_batch_size)
    # num_workers = max(1, args.workers)
    # num_worker_batches = math.ceil(num_batches / num_workers)
    # trainset = trainset.with_epoch(num_worker_batches)
    train_dataloader = make_dataloader_wids(trainset, args.batch_size, shuffle=is_train, num_workers=args.workers, is_dist_sampler=args.distributed and is_train)
    train_dataloader.num_batches = num_batches
    train_dataloader.num_samples = num_samples
    return DataInfo(dataloader=train_dataloader, shared_epoch=shared_epoch)


def padding_collate_fn_for_bert_tokenizer(batch):
    images, texts = zip(*batch)
    # max_text_length = 77 # max([text.size(0) for text in texts])
    global global_context_length
    max_text_length = global_context_length
    # max_text_length = 256 # max([text.size(0) for text in texts])
    # pad these texts to the same length
    padded_texts = []
    attention_masks = []
    for text in texts:
        if text.size(0) > max_text_length:
            # padded_text = text[:max_text_length]
            # randomly select a subsequence of the text
            # start = random.randint(0, text.size(0) - max_text_length)
            # use np.random instead of random to ensure the same random sequence across all workers
            start = np.random.randint(0, text.size(0) - max_text_length)
            padded_text = text[start:start + max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            padded_text = F.pad(text, (pad_size, 0), value=0)
            # padded_text = F.pad(text, (0, pad_size), value=0)
        padded_texts.append(padded_text)
        # Generate attention mask
        attention_mask = torch.ones_like(padded_text)
        attention_mask[padded_text == 0] = 0
        attention_masks.append(attention_mask)
    # Stack padded text tensors using torch.stack
    padded_texts = torch.stack(padded_texts)
    attention_masks = torch.stack(attention_masks)
    # use torch.stack to stack the image tensors together
    images = torch.stack(images)
    return images, padded_texts, attention_masks
    # images = torch.utils.data.dataloader.default_collate(images)
    # return images, padded_texts

def padding_collate_fn_for_bert_tokenizer_idxs(batch):
    images, texts, idxs = zip(*batch)
    # max_text_length = 77 # max([text.size(0) for text in texts])
    global global_context_length
    max_text_length = global_context_length
    # max_text_length = 256 # max([text.size(0) for text in texts])
    # pad these texts to the same length
    padded_texts = []
    attention_masks = []
    for text in texts:
        if text.size(0) > max_text_length:
            # padded_text = text[:max_text_length]
            # randomly select a subsequence of the text
            # start = random.randint(0, text.size(0) - max_text_length)
            # use np.random instead of random to ensure the same random sequence across all workers
            start = np.random.randint(0, text.size(0) - max_text_length)
            padded_text = text[start:start + max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            padded_text = F.pad(text, (pad_size, 0), value=0)
            # padded_text = F.pad(text, (0, pad_size), value=0)
        padded_texts.append(padded_text)
        # Generate attention mask
        attention_mask = torch.ones_like(padded_text)
        attention_mask[padded_text == 0] = 0
        attention_masks.append(attention_mask)
    # Stack padded text tensors using torch.stack
    padded_texts = torch.stack(padded_texts)
    attention_masks = torch.stack(attention_masks)
    # use torch.stack to stack the image tensors together
    images = torch.stack(images)
    return images, padded_texts, attention_masks, idxs
    # images = torch.utils.data.dataloader.default_collate(images)
    # return images, padded_texts


def padding_collate_fn_for_biogpt_tokenizer(batch):
    images, texts = zip(*batch)
    # max_text_length = 77 # max([text.size(0) for text in texts])
    global global_context_length
    max_text_length = global_context_length
    # pad these texts to the same length
    padded_texts = []
    for text in texts:
        if text.size(0) > max_text_length:
            # padded_text = text[:max_text_length]
            # randomly select a subsequence of the text
            # start = random.randint(0, text.size(0) - max_text_length)
            # use np.random instead of random to ensure the same random sequence across all workers
            start = np.random.randint(0, text.size(0) - max_text_length)
            padded_text = text[start:start + max_text_length]
        else:
            pad_size = max_text_length - text.size(0)
            padded_text = F.pad(text, (pad_size, 0), value=1)
            # padded_text = F.pad(text, (0, pad_size), value=1)
        padded_texts.append(padded_text)
    # Stack padded text tensors using torch.stack
    padded_texts = torch.stack(padded_texts)
    # use torch.stack to stack the image tensors together
    images = torch.stack(images)
    return images, padded_texts
    # images = torch.utils.data.dataloader.default_collate(images)
    # return images, padded_texts


def get_json_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    dataset = JsonDataset(
        input_filename,
        preprocess_fn,
        tokenizer=tokenizer
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def load_laconic_weights(laconic_weight_file):
    # via h5
    with h5py.File(laconic_weight_file, 'r') as f:
        laconic_weights = f['top_k_feature_weights'][:]
    return laconic_weights


def get_csv_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None, return_index=False):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    # if tokenizer is a BertTokenizer, then use CsvDatasetBert
    if isinstance(tokenizer, BertTokenizer):
        logging.debug(f'BertTokenizer Dataset: Loading csv data from {input_filename}.')
        dataset = CsvDatasetBert(
            input_filename,
            preprocess_fn,
            img_key=args.csv_img_key,
            caption_key=args.csv_caption_key,
            sep=args.csv_separator,
            tokenizer=tokenizer,
            return_index=return_index,
            suffix=args.csv_suffix
        )
    else:
        if args.laconic:
            dataset = LaconicCsvDataset(
                anchor_csv=input_filename,
                unlabeled_csv=args.laconic_image_csv,
                topk_h5=args.laconic_topk_h5,
                anchor_features_h5=args.assist_feature_h5_image_text_pairs,
                unlabeled_features_h5=args.assist_feature_h5,
                transform=preprocess_fn,
                tokenizer=tokenizer,
                image_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                separator=args.csv_separator,
                anchor_image_prefix=args.csv_suffix,
                unlabeled_image_prefix=args.laconic_image_prefix,
                caption_neighbors=args.laconic_caption_neighbors,
            )
        else:
            dataset = CsvDataset(
                input_filename,
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer,
                return_index=return_index,
                suffix=args.csv_suffix
            )
    num_samples = len(dataset)
    if args.with_repetition:
        if RepetitionDistributedSampler is None:
            raise RuntimeError("with-repetition requires the optional repetition sampler")
        # load repeat pattern from csv file
        repeat_pattern = pd.read_csv(input_filename, sep=args.csv_separator)[args.csv_repeat_pattern_key].tolist()
        # repeat_pattern to int and to np
        repeat_pattern = np.array(repeat_pattern, dtype=int)
        # create a RepetitionShuffler instance
        sampler = RepetitionDistributedSampler(dataset, repetition_pattern=repeat_pattern, real_batch_size=args.batch_size, seed=args.seed) if args.distributed and is_train else None
    else:
        sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    # specialized collates
    if isinstance(tokenizer, BioGptTokenizer):
        collate = padding_collate_fn_for_biogpt_tokenizer
    elif isinstance(tokenizer, BertTokenizer):
        collate = padding_collate_fn_for_bert_tokenizer
    elif args.laconic:
        collate = None
    else:
        collate = None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=not args.no_pin_memory,
        sampler=sampler,
        drop_last=is_train,
        collate_fn=collate,
        persistent_workers=args.workers > 0,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


class SyntheticDataset(Dataset):

    def __init__(
            self,
            transform=None,
            image_size=(224, 224),
            caption="Dummy caption",
            dataset_size=100,
            tokenizer=None,
    ):
        self.transform = transform
        self.image_size = image_size
        self.caption = caption
        self.image = Image.new('RGB', image_size)
        self.dataset_size = dataset_size

        self.preprocess_txt = lambda text: tokenizer(text)[0]

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if self.transform is not None:
            image = self.transform(self.image)
        return image, self.preprocess_txt(self.caption)


def get_synthetic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    image_size = preprocess_fn.transforms[0].size
    dataset = SyntheticDataset(
        transform=preprocess_fn, image_size=image_size, dataset_size=args.train_num_samples, tokenizer=tokenizer)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_dataset_fn(data_path, dataset_type):
    if dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == "csv":
        return get_csv_dataset
    elif dataset_type == "json":
        return get_json_dataset
    elif dataset_type == "synthetic":
        return get_synthetic_dataset
    elif dataset_type == "wids":
        return get_wids_dataset
    elif dataset_type == "auto":
        ext = data_path.split('.')[-1]
        if ext in ['csv', 'tsv']:
            return get_csv_dataset
        elif ext in ['tar']:
            return get_wds_dataset
        else:
            raise ValueError(
                f"Tried to figure out dataset type, but failed for extension {ext}.")
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")
    

def get_data(args, preprocess_fns, epoch=0, tokenizer=None, return_idxs=False):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}

    if args.train_data or args.dataset_type == "synthetic":
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer, return_index=return_idxs)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, args.dataset_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)

    if args.imagenet_val is not None:
        data["imagenet-val"] = get_imagenet(args, preprocess_fns, "val")

    if args.imagenet_v2 is not None:
        data["imagenet-v2"] = get_imagenet(args, preprocess_fns, "v2")

    return data
