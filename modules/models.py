from typing import List, Optional
from collections import namedtuple
import json
import numpy as np
import glob
import os
import torch
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import pickle as pkl
from PIL import Image, UnidentifiedImageError
from requests.exceptions import ConnectionError
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, CLIPVisionModel
from modules import utils
    
class AdaptiveGatedFusion(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        # Instance adaptive gating
        self.inst_importance = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )
        
        self.img_importance = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )
        
        # Feature transformation
        self.inst_transform = nn.Linear(dim, dim)
        self.img_transform = nn.Linear(dim, dim)
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )

        # Learnable residual weight
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, instruction_embs, image_embs):
        # Adaptive importance weights
        inst_weight = self.inst_importance(instruction_embs)  # (bs, 1)
        img_weight = self.img_importance(image_embs)          # (bs, 1)

        # print(f"Instruction weight: {inst_weight.mean().item():.4f} ± {inst_weight.std().item():.4f}")
        # print(f"Image weight: {img_weight.mean().item():.4f} ± {img_weight.std().item():.4f}")
        
        # Normalize weights
        total_weight = inst_weight + img_weight + 1e-8
        inst_weight = inst_weight / total_weight
        img_weight = img_weight / total_weight
        
        # Transform features
        inst_transformed = self.inst_transform(instruction_embs)
        img_transformed = self.img_transform(image_embs)
        
        # Weighted combination
        weighted_inst = inst_weight * inst_transformed
        weighted_img = img_weight * img_transformed
        
        # Final fusion
        combined = torch.cat([weighted_inst, weighted_img], dim=-1)
        output = self.fusion(combined)

        # Residual connection from image embeddings
        output = output + self.residual_weight * image_embs
        
        # Final normalization
        output = F.normalize(output, p=2, dim=1)
        
        return output

class ICArgs:
  freeze_lm: bool = True
  freeze_vm: bool = True
  llm_version: str = 'meta-llama/Llama-3.2-1B-Instruct'
  visual_encoder: str = 'openai/clip-vit-large-patch14'
  emb_dim: Optional[int] = 768
  num_tokens: int = 4  # RET 토큰 개수 추가
  retrieval_token_idx: List[int] = []
  
class ICModel(nn.Module):
  def __init__(self, tokenizer, args: ICArgs = ICArgs()):
    super().__init__()
    self.tokenizer = tokenizer
    self.feature_extractor = utils.get_feature_extractor_for_model(args.visual_encoder, train=False)
    self.image_token = self.tokenizer.cls_token_id # <|image|>
    self.args = args
    self.emb_dim = self.args.emb_dim
    self.max_len = 128

    llm_version = args.llm_version
    visual_encoder = args.visual_encoder
    # n_visual_tokens = args.n_visual_tokens
    print(f"Using {llm_version} for the language model.")
    print(f"Using {visual_encoder} for the visual model.")

    self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    self.lm = AutoModelForCausalLM.from_pretrained(llm_version)
    self.llm_version = llm_version

    if self.args.freeze_lm:
      self.lm.eval()
      print("Freezing the LM.")
      for param in self.lm.parameters():
        param.requires_grad = False
    else:
      self.lm.train()

    self.lm.resize_token_embeddings(len(tokenizer))

    for p in self.lm.get_input_embeddings().parameters():
      p.requires_grad = True

    print("Restoring pretrained weights for the visual model.")
    if 'clip' in visual_encoder:
      self.visual_model = CLIPVisionModel.from_pretrained(visual_encoder)

    
    if self.args.freeze_vm:
      print("Freezing the VM & TM.")
      self.visual_model.eval()
      for param in self.visual_model.parameters():
        param.requires_grad = False
    else:
      self.visual_model.train()

    self.visual_model_name = visual_encoder
    in_dim = 2048 # 1B
    # in_dim = 3072 # 3B
    self.image_encoding_adapter = nn.Linear(1024, self.emb_dim) # (1024, 768)

    self.num_tokens = 4
    self.retrieval_token_idx = args.retrieval_token_idx

    print(f"num_tokens: {self.num_tokens}, retrieval_token_idx: {self.retrieval_token_idx}")
    
    # Multi-token instruction processor (GILL 방식)
    self.ret_token_fc = nn.Sequential(
        nn.Linear(in_dim * self.num_tokens, self.emb_dim),  # (2048*4, 768)
        nn.ReLU(),
        nn.Linear(self.emb_dim, self.emb_dim)
    )

    # CrossAttention Fusion 추가
    self.cross_attention_fusion = AdaptiveGatedFusion(self.emb_dim)
    
  def freeze_layer(self, layer):
        for param in layer.parameters():
            param.requires_grad = False

  def get_instruction_embs(self, instruction, mode: str = 'train'):
    if mode == 'inference':
        ret_tokens = ''.join([f'[RET{i}]' for i in range(4)])
        
        instruction = f"### Instruction: {instruction}"
        instruction = f'{instruction}{ret_tokens}'
    inputs = self.tokenizer(
        instruction,
        return_tensors="pt",
        padding='max_length',
        truncation=True,
        max_length=self.max_len)
    
    input_ids = inputs.input_ids.cuda()
    attention_mask = inputs.attention_mask.cuda()
    
    outputs = self.lm(input_ids, attention_mask=attention_mask, output_hidden_states=True)
    hidden_state = outputs.hidden_states[-1]

    # 실제 시퀀스 길이 기준으로 RET 토큰 위치 찾기
    seq_lengths = attention_mask.sum(dim=1)  # 각 배치의 실제 길이
    
    batch_size = hidden_state.shape[0]
    ret_tokens_hidden_list = []
    
    for i in range(batch_size):
        seq_len = seq_lengths[i]
        # 실제 시퀀스의 마지막 num_tokens개 추출
        start_idx = max(0, seq_len - self.num_tokens)
        end_idx = seq_len
        ret_tokens = hidden_state[i, start_idx:end_idx, :]  # (num_tokens, hidden_dim)
        
        # 만약 시퀀스가 num_tokens보다 짧으면 패딩
        if ret_tokens.shape[0] < self.num_tokens:
            padding = torch.zeros(self.num_tokens - ret_tokens.shape[0], ret_tokens.shape[1], 
                                device=ret_tokens.device, dtype=ret_tokens.dtype)
            ret_tokens = torch.cat([padding, ret_tokens], dim=0)
        
        ret_tokens_hidden_list.append(ret_tokens)
    
    ret_tokens_hidden = torch.stack(ret_tokens_hidden_list, dim=0)  # (bs, num_tokens, hidden_dim)
    
    # Flatten하여 FC layer 통과
    bs, num_tokens, hidden_dim = ret_tokens_hidden.shape
    ret_tokens_flat = ret_tokens_hidden.reshape(bs, -1)  # (bs, num_tokens*hidden_dim)
    
    inst_embs = self.ret_token_fc(ret_tokens_flat)  # (bs, 768)
    
    return inst_embs
  
  def get_visual_embs(self, pixel_values: torch.FloatTensor):
    # Extract visual embeddings from the vision encoder.
    outputs = self.visual_model(pixel_values)
    visual_embs = outputs.pooler_output
    visual_embs = self.image_encoding_adapter(visual_embs)
    visual_embs = visual_embs / visual_embs.norm(dim=1, keepdim=True)
    return visual_embs

  def train(self, mode=True):
    super(ICModel, self).train(mode=mode)
    # Overwrite train() to ensure frozen models remain frozen.
    if self.args.freeze_lm:
      self.lm.eval()
    if self.args.freeze_vm:
      self.visual_model.eval()

  def forward(
    self,
    query_images: torch.FloatTensor,
    target_images: torch.FloatTensor,
    instruction: torch.LongTensor,
  ):
    # query, target 이미지 임베딩
    query_images = self.get_visual_embs(query_images) # [bs, 768]
    target_images = self.get_visual_embs(target_images) # [bs, 768]

    # Instruction 임베딩 (새로운 방식)
    instruction_embs = self.get_instruction_embs(instruction)  # (bs, 768)
    
    # 정규화 (기존 코드의 normalize 부분 제거하고 여기서 통합)
    instruction_embs = F.normalize(instruction_embs, p=2, dim=1)
    
    # CrossAttention Fusion (기존 concatenation 대체)
    query_controllable_embs = self.cross_attention_fusion(instruction_embs, query_images)
    target_controllable_embs = self.cross_attention_fusion(instruction_embs, target_images)
    
    # 최종 정규화 및 스케일링
    query_controllable_embs = F.normalize(query_controllable_embs, p=2, dim=1)
    target_controllable_embs = F.normalize(target_controllable_embs, p=2, dim=1)
    
    # Logit scaling
    logit_scale = self.logit_scale.exp()
    query_controllable_embs = logit_scale * query_controllable_embs
    target_controllable_embs = logit_scale * target_controllable_embs

    return query_controllable_embs, target_controllable_embs

  
class IC(nn.Module):
  def __init__(self, tokenizer, model_args: Optional[ICArgs] = None,
               path_array: Optional[List[str]] = None, emb_matrix: Optional[torch.tensor] = None, device: Optional[str] = None):
    super().__init__()
    self.model = ICModel(tokenizer, model_args)
    self.path_array = path_array
    self.emb_matrix = emb_matrix
    self.device = device 
    self.categories = None

  def __call__(self, query_images: Tensor, target_images: Tensor,  instruction: Optional[Tensor] = None) -> Tensor:
      output = self.model(
        query_images = query_images,
        target_images = target_images,
        instruction = instruction)
      return output
  
  def get_controllable_embs(self, pixel_values, instruction):
    instruction_embs = self.model.get_instruction_embs(instruction, mode="inference")  # 새로운 방식 사용
    instruction_embs = F.normalize(instruction_embs, p=2, dim=1)
    
    pixel_values = pixel_values.to(device="cuda", dtype=torch.float16)
    pixel_values = pixel_values[None, ...]
    visual_embs = self.model.get_visual_embs(pixel_values)
    
    # CrossAttention 사용
    controllable_embs = self.model.cross_attention_fusion(instruction_embs, visual_embs)
    controllable_embs = F.normalize(controllable_embs, p=2, dim=1)

    logit_scale = self.model.logit_scale.exp()
    controllable_embs = logit_scale * controllable_embs
    
    return controllable_embs

    
def load_ic(model_dir: str, mode: str) -> IC:
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  model_args_path = os.path.join(model_dir, 'model_args.json')
  model_ckpt_path = os.path.join(model_dir, 'ckpt_pruned.pth.tar')

  print(f"Loading model from: {model_dir}")
  print(f"Mode: {mode}")
  print(f"Device: {device}")

  # 🔍 1. 파일 존재 확인
  if not os.path.exists(model_args_path):
      raise FileNotFoundError(f"Model args not found: {model_args_path}")
  if not os.path.exists(model_ckpt_path):
      raise FileNotFoundError(f"Model checkpoint not found: {model_ckpt_path}")
  
  # 2. Embedding 파일들 로드 (inference 모드에서만)
  embs_paths = []
  path_array = []
  emb_matrix = []
  
  if mode == 'inference':
      embs_paths = [s for s in glob.glob(os.path.join(model_dir, 'target_synthetic_new.pkl'))] # target_synthetic_new, target_real, target_synthetic_unknown
      if not embs_paths:
          print("⚠️  Warning: No embedding files found. Using empty database.")
      
      for p in embs_paths:
          with open(p, 'rb') as wf:
              train_embs_data = pkl.load(wf)
              path_array.extend(train_embs_data['paths'])
              emb_matrix.append(train_embs_data['embeddings'])
      
      print(f"📊 Loaded {len(path_array)} embeddings from {len(embs_paths)} files")

  with open(model_args_path, 'r') as f:
    model_kwargs = json.load(f)

  print(f"🔧 Model config: {model_kwargs}")

  # Initialize tokenizer.
  tokenizer = AutoTokenizer.from_pretrained(model_kwargs['llm_version'])
  # Add an summary token for loss masking (and visualization) purposes.
  if tokenizer.pad_token is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

  tokenizer.add_special_tokens({"cls_token": "<|image|>"})
    
  # 🚨 중요: RET 토큰들 추가 (학습 시와 동일하게)
  num_tokens = model_kwargs.get('num_tokens', 4)
  for i in range(num_tokens):
      tokenizer.add_tokens(f'[RET{i}]')

  print(f"✅ Added {num_tokens} RET tokens. Vocab size: {len(tokenizer)}")

  args = namedtuple('args', model_kwargs)(**model_kwargs)

  # Initialize model for inference.
  if mode == 'inference':
    model = IC(tokenizer, args, path_array=path_array, emb_matrix=emb_matrix, device = device)
  elif mode == 'embedding':
    model = IC(tokenizer, args, device = device)
  else:
    print('wrong mode')
    
  model = model.eval()
  model = model.float()
  model = model.cuda()
  print("🏗️  Model initialized successfully")

  # 7. 체크포인트 로드 및 검증
  print(f"📥 Loading checkpoint: {model_ckpt_path}")
  
  checkpoint = torch.load(model_ckpt_path, map_location=device)
  
  print(f"📋 Checkpoint keys: {list(checkpoint.keys())}")
  
  if 'state_dict' not in checkpoint:
      raise KeyError("'state_dict' not found in checkpoint")
  
  # 🚨 중요: Vocabulary 크기 검증
  if 'model.lm.model.embed_tokens.weight' in checkpoint['state_dict']:
      saved_vocab_size = checkpoint['state_dict']['model.lm.model.embed_tokens.weight'].shape[0]
      current_vocab_size = len(tokenizer)
      
      print(f"🔍 Vocab size - Saved: {saved_vocab_size}, Current: {current_vocab_size}")
      
      if current_vocab_size != saved_vocab_size:
          print(f"⚠️  Vocabulary size mismatch! This might cause issues.")
          print(f"   Consider retraining or using compatible tokenizer.")
  
  # 8. 모델 weights 로드
  missing_keys, unexpected_keys = model.load_state_dict(checkpoint['state_dict'], strict=False)
  
  if missing_keys:
      print(f"⚠️  Missing keys: {missing_keys}")
  if unexpected_keys:
      print(f"⚠️  Unexpected keys: {unexpected_keys}")
  
  print("✅ Model weights loaded successfully")

  if mode == 'inference' and emb_matrix:
      print("🔧 Processing embedding matrix for inference...")
      
      # 🎯 path_array 처리 (카테고리 정보 분리)
      clean_paths = []
      categories = []
      
      for path_with_category in path_array:
          if '|' in path_with_category:
              path, category = path_with_category.rsplit('|', 1)
              clean_paths.append(path)
              categories.append(category)
          else:
              clean_paths.append(path_with_category)
              categories.append("unknown")
      
      # 임베딩 매트릭스 처리
      emb_matrix = [tensor for sublist in emb_matrix for tensor in sublist]
      emb_matrix = np.concatenate(emb_matrix, axis=0)
      emb_matrix = torch.tensor(emb_matrix).to(device)
      emb_matrix = emb_matrix / emb_matrix.norm(dim=1, keepdim=True)
      emb_matrix = [tensor.cpu().detach().numpy() for tensor in emb_matrix]
      
      # 🎯 모델에 깔끔한 정보 저장
      model.emb_matrix = emb_matrix
      model.path_array = clean_paths      # 깔끔한 경로만
      model.categories = categories       # 카테고리 정보 별도
      
      print(f"🎯 Embedding matrix ready: {len(emb_matrix)} vectors")
      print(f"📊 Categories: {set(categories)}")
    
  # 10. 최종 검증
  print("🧪 Running model validation...")
  try:
      # 간단한 forward pass 테스트
      with torch.no_grad():
          dummy_instruction = "Test instruction"
          dummy_pixels = torch.randn(3, 224, 224).to(device).half()
          test_emb = model.get_controllable_embs(dummy_pixels, dummy_instruction, mode="inference")
          print(f"✅ Test embedding shape: {test_emb.shape}, norm: {test_emb.norm():.4f}")
  except Exception as e:
      print(f"❌ Model validation failed: {e}")
      raise
  
  print("🎉 Model loading completed successfully!")
  return model