from enum import Enum
import subprocess
import sys
import shutil
import os
import numpy as np
import itertools
import torch
import torch.nn as nn
import torch.distributed as dist
from torchvision.transforms import functional as F
from torchvision import transforms as T
from transformers import AutoProcessor, AutoTokenizer, AutoFeatureExtractor
from PIL import Image, ImageDraw, ImageFont, ImageOps
import random
import requests
from io import BytesIO

def get_image_from_url(img_path: str):
    img = Image.open(img_path)
    img = img.resize((224, 224))
    img = img.convert('RGB')
    return img


def dump_git_status(out_file=sys.stdout, exclude_file_patterns=['*.ipynb', '*.th', '*.sh', '*.txt', '*.json']):
    """Logs git status to stdout."""
    subprocess.call('git rev-parse HEAD', shell=True, stdout=out_file)
    subprocess.call('echo', shell=True, stdout=out_file)
    exclude_string = ''
    subprocess.call('git --no-pager diff -- . {}'.format(exclude_string), shell=True, stdout=out_file)
  
def get_feature_extractor_for_model(model_name: str, image_size: int = 224, train: bool = True):
    print(f'Using HuggingFace AutoFeatureExtractor for {model_name}.')
    image_processor = AutoFeatureExtractor.from_pretrained(model_name)
    # image_processor = AutoProcessor.from_pretrained(model_name)
    return image_processor

def get_pixel_values_for_model(feature_extractor, img):
    pixel_values = feature_extractor(img, return_tensors="pt").pixel_values[0, ...]  # (3, H, W)
    if pixel_values.is_cuda:
      pixel_values = pixel_values.cpu()

    # NumPy 배열로 변환
    pixel_values = pixel_values.numpy()
    return pixel_values
  
def save_checkpoint(state, is_best, filename='checkpoint'):
  torch.save(state, filename + '.pth.tar')
  if is_best:
    shutil.copyfile(filename + '.pth.tar', filename + '_best.pth.tar')

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    _similarity = dot_product / (norm_v1 * norm_v2)
    return _similarity

def get_top_k_lists_with_similarity(query_embedding, embeddings, path_array, categories=None):
    """
    카테고리 정보를 포함한 Top-K 리스트 반환
    """
    similarities = np.array([cosine_similarity(query_embedding, emb) for emb in embeddings])
    sorted_indices = np.argsort(-similarities.ravel())
    
    def get_topk_with_sim(k):
        indices = sorted_indices[:k]
        # print(f"Top-{k} indices: {indices}")
        # print(f"Top-{k} similarities: {similarities[indices]}")
        
        results = []
        for i in indices:
            filename = os.path.basename(path_array[i])
            full_path = path_array[i]
            
            # 🚨 수정: similarity 값을 확실히 float로 변환
            if hasattr(similarities[i], '__len__') and len(similarities[i]) > 0:
                similarity = float(similarities[i][0])
            else:
                similarity = float(similarities[i])
            
            category = categories[i] if categories else "unknown"
            
            # 🚨 수정: 튜플로 반환하여 unpacking 가능하게
            results.append((filename, similarity, full_path, category))
            
        return results
    
    top_1 = get_topk_with_sim(1)
    top_5 = get_topk_with_sim(5)
    top_10 = get_topk_with_sim(10)
    
    return top_1, top_5, top_10

def accuracy(output, target, padding, topk=(1,)):
  """Computes the accuracy over the k top predictions for the specified values of k"""
  
  # no_grad? 이거 warning
  # with torch.no_grad():
  maxk = max(topk)
  if output.shape[-1] < maxk:
    print(f"[WARNING] Less than {maxk} predictions available. Using {output.shape[-1]} for topk.")

  maxk = min(maxk, output.shape[-1])
  batch_size = target.size(0)

    # Take topk along the last dimension.
  _, pred = output.topk(maxk, -1, True, True)  # (N, T, topk)

  mask = (target != padding).type(target.dtype)
  target_expand = target[..., None].expand_as(pred)
  correct = pred.eq(target_expand)
  correct = correct * mask[..., None].expand_as(correct)
    # print(mask.sum())
  res = []
  for k in topk:
    correct_k = correct[..., :k].reshape(-1).float().sum(0, keepdim=True)
    # print("correct_k: ", correct_k)
    res.append(correct_k.mul_(100.0 / mask.sum()))
  return res

def get_params_count(model, max_name_len: int = 60):
  params = [(name[:max_name_len], p.numel(), str(tuple(p.shape)), p.requires_grad) for name, p in model.named_parameters()]
  total_trainable_params = sum([x[1] for x in params if x[-1]])
  total_nontrainable_params = sum([x[1] for x in params if not x[-1]])
  return params, total_trainable_params, total_nontrainable_params


def get_params_count_str(model, max_name_len: int = 60):
  padding = 70  # Hardcoded depending on desired amount of padding and separators.
  params, total_trainable_params, total_nontrainable_params = get_params_count(model, max_name_len)
  param_counts_text = ''
  param_counts_text += '=' * (max_name_len + padding) + '\n'
  param_counts_text += f'| {"Module":<{max_name_len}} | {"Trainable":<10} | {"Shape":>15} | {"Param Count":>12} |\n'
  param_counts_text += '-' * (max_name_len + padding) + '\n'
  for name, param_count, shape, trainable in params:
    param_counts_text += f'| {name:<{max_name_len}} | {"True" if trainable else "False":<10} | {shape:>15} | {param_count:>12,} |\n'
  param_counts_text += '-' * (max_name_len + padding) + '\n'
  param_counts_text += f'| {"Total trainable params":<{max_name_len}} | {"":<10} | {"":<15} | {total_trainable_params:>12,} |\n'
  param_counts_text += f'| {"Total non-trainable params":<{max_name_len}} | {"":<10} | {"":<15} | {total_nontrainable_params:>12,} |\n'
  param_counts_text += '=' * (max_name_len + padding) + '\n'
  return param_counts_text


class Summary(Enum):
  NONE = 0
  AVERAGE = 1
  SUM = 2
  COUNT = 3


class ProgressMeter(object):
  def __init__(self, num_batches, meters, prefix=""):
    self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
    self.meters = meters
    self.prefix = prefix

  def display(self, batch):
    entries = [self.prefix + self.batch_fmtstr.format(batch)]
    entries += [str(meter) for meter in self.meters]
    print('\t'.join(entries))
    
  def display_summary(self):
    entries = [" *"]
    entries += [meter.summary() for meter in self.meters]
    print(' '.join(entries))

  def _get_batch_fmtstr(self, num_batches):
    num_digits = len(str(num_batches // 1))
    fmt = '{:' + str(num_digits) + 'd}'
    return '[' + fmt + '/' + fmt.format(num_batches) + ']'


class AverageMeter(object):
  """Computes and stores the average and current value"""
  def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
    self.name = name
    self.fmt = fmt
    self.summary_type = summary_type
    self.reset()

  def reset(self):
    self.val = 0
    self.avg = 0
    self.sum = 0
    self.count = 0

  def update(self, val, n=1):
    self.val = val
    self.sum += val * n
    self.count += n
    self.avg = self.sum / self.count

  def all_reduce(self):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
    dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
    self.sum, self.count = total.tolist()
    self.avg = self.sum / self.count

  def __str__(self):
    fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
    return fmtstr.format(**self.__dict__)
  
  def summary(self):
    fmtstr = ''
    if self.summary_type is Summary.NONE:
      fmtstr = ''
    elif self.summary_type is Summary.AVERAGE:
      fmtstr = '{name} {avg:.3f}'
    elif self.summary_type is Summary.SUM:
      fmtstr = '{name} {sum:.3f}'
    elif self.summary_type is Summary.COUNT:
      fmtstr = '{name} {count:.3f}'
    else:
      raise ValueError('invalid summary type %r' % self.summary_type)
    
    return fmtstr.format(**self.__dict__)