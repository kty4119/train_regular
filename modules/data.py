from typing import Optional, Tuple, List
import collections
import logging
import os
import numpy as np
import pandas as pd
import json
import glob
import re
from collections import defaultdict
import torch
import random
import torchvision.datasets as datasets
from torchvision import transforms as T
from PIL import Image, ImageFont
from torch.utils.data import Dataset
from modules import utils
from modules import new_instructions

def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch)

def get_datasets(split:str, tokenizer, retrieval_token_idx=None, num_tokens=4) -> List[Dataset]:
    dataset_paths = []
    dataset_dir = "/home/kty4119/CR/Train/datasets/results/image_pairs/"
    

    visual_model = 'openai/clip-vit-large-patch14'
    if split == 'train':
      image_data_dirs = []
      image_data_dirs.append("/home/kty4119/CR/Train/datasets/results/images/")
      image_data_dirs.append("/home/kty4119/CR/Train/datasets/results/images/")
      image_data_dirs.append("/home/kty4119/CR/Train/datasets/results/images/")
      dataset_paths = [
        f'{dataset_dir}action_train_pairs.json',
        f'{dataset_dir}background_train_pairs.json',
        f'{dataset_dir}color_train_pairs.json'
        ]
    elif split == 'val':
      image_data_dirs = []
      image_data_dirs.append("/home/kty4119/CR/Train/datasets/results/images/")
      image_data_dirs.append("/home/kty4119/CR/Train/datasets/results/images/")
      image_data_dirs.append("/home/kty4119/CR/Train/datasets/results/images/")
      dataset_paths = [
        f'{dataset_dir}action_val_pairs.json',
        f'{dataset_dir}background_val_pairs.json',
        f'{dataset_dir}color_val_pairs.json'
      ]
    else:
      raise NotImplementedError

    datasets = [JsonDataset(path, image_dir, tokenizer, 'images_pair', 'query_image', 'target_image',
        'caption', visual_model, max_len=80, image_size=224, retrieval_token_idx=retrieval_token_idx, num_tokens=num_tokens)
        for (path, image_dir) in zip(dataset_paths, image_data_dirs)]

    return datasets

class JsonDataset(Dataset):
  def __init__(self, input_filename, base_image_dir, tokenizer, image_pair, query_image ,target_image,
               caption_key, feature_extractor_model: str, max_len: int = 90, 
               image_size: int = 224, retrieval_token_idx: List[int] = None, num_tokens: int = 4):
    logging.debug(f'Loading json data from {input_filename}.')
    print(input_filename)
    with open(input_filename, 'r') as file:
      df = json.load(file)
    self.instruction_type = input_filename.split('/')[-1].split('_')[0] # action_pair_200.json과 같은 형태로 이름짓기
    self.base_image_dir = base_image_dir
    self.query_image_images = [item[query_image] for item in df[image_pair]]
    self.target_image_images = [item[target_image] for item in df[image_pair]]
    print(self.instruction_type, "query test", self.query_image_images[0])
    print(self.instruction_type, "target test", self.target_image_images[0])
    assert len(self.query_image_images) == len(self.target_image_images)

    self.feature_extractor_model = feature_extractor_model
    self.feature_extractor = utils.get_feature_extractor_for_model(feature_extractor_model)

    self.image_size = image_size
    self.tokenizer = tokenizer
    self.max_len = max_len
    self.retrieval_token_idx = retrieval_token_idx or []
    self.num_tokens = num_tokens
    logging.debug('Done loading data.')

  def __len__(self):
    return len(self.target_image_images)

  def __getitem__(self, idx):
    while True:
      query_image_path = os.path.join(self.base_image_dir, str(self.query_image_images[idx]))
      target_image_path = os.path.join(self.base_image_dir, str(self.target_image_images[idx]))
      
      try:
        query_img = Image.open(query_image_path)
        query_images = utils.get_pixel_values_for_model(self.feature_extractor, query_img)
        target_img = Image.open(target_image_path)
        target_images = utils.get_pixel_values_for_model(self.feature_extractor, target_img)

        # Generation mode.
        if self.instruction_type == 'action':
          length = random.choice(new_instructions.LENGTH_LIST)
          if length == "short":
            instruction = f"### Instruction: {random.choice(new_instructions.ACTION_SHORT)}"
          elif length == "medium":
            instruction = f"### Instruction: {random.choice(new_instructions.ACTION_MEDIUM)}"
          else:
             instruction = f"### Instruction: {random.choice(new_instructions.ACTION_LONG)}"
        elif self.instruction_type == 'background':
          length = random.choice(new_instructions.LENGTH_LIST)
          if length == "short":
            instruction = f"### Instruction: {random.choice(new_instructions.BACKGROUND_SHORT)}"
          elif length == "medium":
            instruction = f"### Instruction: {random.choice(new_instructions.BACKGROUND_MEDIUM)}"
          else:
            instruction = f"### Instruction: {random.choice(new_instructions.BACKGROUND_LONG)}"
        elif self.instruction_type == 'color':
          length = random.choice(new_instructions.LENGTH_LIST)
          if length == "short":
            instruction = f"### Instruction: {random.choice(new_instructions.COLOR_SHORT)}"
          elif length == "medium":
            instruction = f"### Instruction: {random.choice(new_instructions.COLOR_MEDIUM)}"
          else:
            instruction = f"### Instruction: {random.choice(new_instructions.COLOR_LONG)}"
        else:
          print("wrong instruction !!!\n\n\n\n\n\n\n\n\n\n\n\n==========")

        ret_tokens = ''.join([f'[RET{i}]' for i in range(self.num_tokens)])
        instruction = f'{instruction}{ret_tokens}'

        return query_images, target_images, instruction
      
      except Exception as e:
        print(f'Error reading for {query_image_path}, {target_image_path}: {e}')
        # Pick a new example at random.
        idx = np.random.randint(0, len(self)-1)