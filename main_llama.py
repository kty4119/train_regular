import argparse
from collections import OrderedDict
import json
import os
import random
import sys
from tqdm import tqdm
import time
import warnings
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
from torch.optim.lr_scheduler import StepLR
from warmup_scheduler import GradualWarmupScheduler
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.datasets as datasets
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import torchvision
from transformers import AutoTokenizer

from modules import utils
from modules import data as data
from modules import models as models

from modules import loss as losses_utils
from modules import validate as validate

# Disable tokenizer parallelism.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

llm_models = ['meta-llama/Llama-3.2-1B-Instruct', 'meta-llama/Llama-3.2-3B-Instruct']
datasets = ['coco']
best_score = 0  # Variable to keep track of best model so far.


def parse_args(args):
    parser = argparse.ArgumentParser(description='Model training')
    ### LLM and visual model arguments
    parser.add_argument('--llm-version', default='meta-llama/Llama-3.2-1B-Instruct',
                      choices=llm_models,
                      help='LLM versions: ' +
                        ' | '.join(llm_models) +
                        ' (default: "meta-llama/Llama-3.2-1B-Instruct")')
    parser.add_argument('--visual-model', default='openai/clip-vit-large-patch14', type=str,
                      help="Visual encoder to use.")
    ### Dataset and logging arguments
    parser.add_argument('--dataset-dir', default='/home/kty4119/ic_1/', type=str,
                help='Dataset directory containing .json files.')
    parser.add_argument('--image-dir', default='/home/kty4119/ic_1/', type=str,
                help='Dataset directory containing image folders.')
    parser.add_argument('--log-base-dir', default='./ic_llama_runs', type=str,
                help='Base directory to write logs and ckpts to.')
    parser.add_argument('--exp-name', default='frozen', type=str,
                help='Name of experiment, used for saving checkpoints.')

    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                help='number of data loading workers (default: 4)')
    parser.add_argument('--epochs', default=5, type=int, metavar='N',
                help='number of total epochs to run')
    parser.add_argument('--steps_per_epoch', default=2000, type=int, metavar='N',
                help='number of training steps per epoch')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                help='manual epoch number (useful on restarts)')
    parser.add_argument('--val_steps_per_epoch', default=-1, type=int, metavar='N',
                help='number of validation steps per epoch')
    parser.add_argument('-b', '--batch-size', default=100, type=int,
                metavar='N',
                help='mini-batch size (default: 100), this is the total '
                'batch size of all GPUs on the current node when '
                'using Data Parallel or Distributed Data Parallel')
    parser.add_argument('--val-batch-size', default=None, type=int)
    parser.add_argument('--lr', '--learning-rate', default=0.00005, type=float,
                metavar='LR', help='initial learning rate', dest='lr')
    parser.add_argument('--lr-warmup-steps', default=100, type=int,
                metavar='N', help='Number of steps to warm up lr.')
    parser.add_argument('--lr_schedule_step_size', default=10, type=int,
                metavar='N', help='Number of steps before decaying lr.')
    parser.add_argument('--lr_schedule_gamma', default=0.1, type=float,
                metavar='N', help='Decay parameter for learning rate scheduler.')
    parser.add_argument('--grad-accumulation-steps', default=1, type=int, metavar='N',
                        help='number of gradient accumulation steps')
    parser.add_argument('--grad-clip', default=1.0, type=float, help='gradient clipping amount')

    parser.add_argument('--precision', default='fp16', type=str, choices=['fp32', 'fp16', 'bf16'],
                        help="What precision to train in.")
    
    parser.add_argument('--loss-scale', type=float, default=2.0, help="Scale on retrieval loss.")


    parser.add_argument('--image-size', default=224, type=int, metavar='N', help='Size of images.')
    parser.add_argument('--emb-dim', default=768, type=int, metavar='N', help='Embedding dimension.')
    parser.add_argument('--n-retrieval-tokens', default=4, type=int, metavar='N',)

    parser.add_argument('--use_text_embed_layernorm', action='store_true', default=False, help="Whether to use layer norm on the text embeddings for retrieval.")
    parser.add_argument('--use_image_embed_norm', action='store_true', default=False, help="Whether to use norm on the image embeddings to make them equal to language.")
    parser.add_argument('--max-len', default=128, type=int,
                metavar='N', help='Maximum length to truncate captions / generations to.')
    parser.add_argument('--n-visual-tokens', default=1, type=int,
            metavar='N', help='Number of visual tokens to use for the Frozen model.')


    parser.add_argument('--beta1', default=0.9, type=float, metavar='M',
                help='beta1 for Adam')
    parser.add_argument('--beta2', default=0.95, type=float, metavar='M',
                help='beta2 for Adam')
    parser.add_argument('--wd', '--weight-decay', default=0.01, type=float,
                metavar='W', help='weight decay (default: 0.01)',
                dest='weight_decay')
    parser.add_argument('-p', '--print-freq', default=100, type=int,
                metavar='N', help='print frequency (default: 10)')
    parser.add_argument('--resume', default='', type=str, metavar='PATH',
                help='path to latest checkpoint (default: none)')
    parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                help='evaluate model on validation set')
    parser.add_argument('--world-size', default=-1, type=int,
                help='number of nodes for distributed training')
    parser.add_argument('--rank', default=-1, type=int,
                help='node rank for distributed training')
    parser.add_argument('--dist-url', default='tcp://127.0.0.1:1337', type=str,
                help='url used to set up distributed training')
    parser.add_argument('--dist-backend', default='nccl', type=str,
                help='distributed backend')
    parser.add_argument('--seed', default=2026, type=int,
                help='seed for initializing training. ')
    parser.add_argument('--gpu', default=None, type=int,
                help='GPU id to use.')
    parser.add_argument('--multiprocessing-distributed', action='store_true',
                help='Use multi-processing distributed training to launch '
                'N processes per node, which has N GPUs. This is the '
                'fastest way to use PyTorch for either single node or '
                'multi node data parallel training')
    return parser.parse_args(args)


def main(args):
    args = parse_args(args)
    i = 1
    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    while os.path.exists(args.log_dir):
        args.log_dir = os.path.join(args.log_base_dir, f'{args.exp_name}_{i}')
        i += 1
    os.makedirs(args.log_dir)

    with open(os.path.join(args.log_dir, f'args.json'), 'w') as wf:
        json.dump(vars(args), wf, indent=4)

    with open(os.path.join(args.log_dir, f'git_info.txt'), 'w') as wf:
        utils.dump_git_status(out_file=wf)

    print(f'Logging to {args.log_dir}.')

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                'This will turn on the CUDNN deterministic setting, '
                'which can slow down your training considerably! '
                'You may see unexpected behavior when restarting '
                'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
        main_worker(args.gpu, ngpus_per_node, args)
        
def main_worker(gpu, ngpus_per_node, args):
    global best_score
    args.gpu = gpu
    
    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
        # For multiprocessing distributed training, rank needs to be the
        # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                    world_size=args.world_size, rank=args.rank)
        
    # Create model
    model_args = models.ICArgs()
    model_args.llm_version = args.llm_version
    model_args.visual_encoder = args.visual_model
    model_args.freeze_lm = True
    model_args.freeze_vm = True
    model_args.emb_dim = args.emb_dim
    model_args.use_image_embed_norm = args.use_image_embed_norm
    model_args.use_text_embed_layernorm = args.use_text_embed_layernorm
    model_args.n_retrieval_tokens = args.n_retrieval_tokens
    
    tokenizer = AutoTokenizer.from_pretrained(args.llm_version)
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print("tokenizer.pad_token, tokenizer.eos_token:", tokenizer.pad_token, tokenizer.eos_token)

    tokenizer.add_special_tokens({"cls_token": "<|image|>"})  # add special image token to tokenizer

    model_args.retrieval_token_idx = []
    args.retrieval_token_idx = []
    print('Adding [RET] token to vocabulary.')
    print('Before adding new token, tokenizer("[RET]") =', tokenizer('[RET]', add_special_tokens=False))
    for i in range(model_args.n_retrieval_tokens):
        print(f'Adding [RET{i}] token to vocabulary.')
        print(f'Before adding new token, tokenizer("[RET{i}]") =', tokenizer(f'[RET{i}]', add_special_tokens=False))
        num_added_tokens = tokenizer.add_tokens(f'[RET{i}]')
        print(f'After adding {num_added_tokens} new tokens, tokenizer("[RET{i}]") =', tokenizer(f'[RET{i}]', add_special_tokens=False))
        ret_token_idx = tokenizer(f'[RET{i}]', add_special_tokens=False).input_ids
        assert len(ret_token_idx) == 1, ret_token_idx
        model_args.retrieval_token_idx.append(ret_token_idx[0])
        args.retrieval_token_idx.append(ret_token_idx[0])
    
    # Save model args to disk.
    with open(os.path.join(args.log_dir, 'model_args.json'), 'w') as f:
        json.dump(vars(model_args), f, indent=4)

    model = models.IC(tokenizer, model_args)
    if args.precision == 'fp16':
        model = model.float()
    elif args.precision == 'bf16':
        model = model.bfloat16()

    # Print parameters and count of model.
    param_counts_text = utils.get_params_count_str(model)
    with open(os.path.join(args.log_dir, 'param_count.txt'), 'w') as f:
        f.write(param_counts_text)

    # Log trainable parameters to Tensorboard.
    _, total_trainable_params, total_nontrainable_params = utils.get_params_count(model)
    writer = SummaryWriter(args.log_dir)
    writer.add_scalar('params/total', total_trainable_params + total_nontrainable_params, 0)
    writer.add_scalar('params/total_trainable', total_trainable_params, 0)
    writer.add_scalar('params/total_non_trainable', total_nontrainable_params, 0)
    writer.close()

    if not torch.cuda.is_available():
        print('WARNING: using CPU, this will be slow!')
        model = torch.nn.DataParallel(model)
    elif args.distributed:
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            # When using a single GPU per process and per
            # DistributedDataParallel, we need to divide the batch size
            # ourselves based on the total number of GPUs of the current node.
            args.batch_size = int(args.batch_size / ngpus_per_node)
            args.val_batch_size = int((args.val_batch_size or args.batch_size) / ngpus_per_node)
            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
        else:
            model.cuda()
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # define optimizer, and learning rate scheduler
    criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    optimizer_cls = torch.optim.AdamW
    print('Using torch.optim.AdamW as the optimizer.')
    optimizer = optimizer_cls(model.parameters(), args.lr,
                    betas=(args.beta1, args.beta2),
                    weight_decay=args.weight_decay,
                    eps=1e-8)

    """Sets the learning rate to the initial LR decayed by 10 every 5 epochs"""
    scheduler_steplr = StepLR(optimizer, step_size=args.lr_schedule_step_size * args.steps_per_epoch, gamma=args.lr_schedule_gamma)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1.0, total_epoch=args.lr_warmup_steps, after_scheduler=scheduler_steplr)
    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            model.module.load_state_dict(checkpoint['state_dict'], strict=False)
            print("=> loaded checkpoint '{}'"
                .format(args.resume))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    cudnn.benchmark = True
    
    # Data loading code
    train_datasets = data.get_datasets('train', tokenizer,retrieval_token_idx=args.retrieval_token_idx,
                             num_tokens=model_args.n_retrieval_tokens)
    val_datasets = data.get_datasets('val', tokenizer, retrieval_token_idx=args.retrieval_token_idx,
                             num_tokens=model_args.n_retrieval_tokens)

    if args.distributed:
        # 각 데이터셋별로 개별 sampler 생성
        action_train_sampler = torch.utils.data.distributed.DistributedSampler(train_datasets[0], drop_last=True)
        background_train_sampler = torch.utils.data.distributed.DistributedSampler(train_datasets[1], drop_last=True)
        color_train_sampler = torch.utils.data.distributed.DistributedSampler(train_datasets[2], drop_last=True)

        train_samplers = {
            'action': action_train_sampler,
            'background': background_train_sampler,
            'color': color_train_sampler
        }
        
        action_val_sampler = torch.utils.data.distributed.DistributedSampler(val_datasets[0], shuffle=False, drop_last=True)
        background_val_sampler = torch.utils.data.distributed.DistributedSampler(val_datasets[1], shuffle=False, drop_last=True)
        color_val_sampler = torch.utils.data.distributed.DistributedSampler(val_datasets[2], shuffle=False, drop_last=True)
        
        # 각 카테고리별 DataLoader 생성 (distributed 환경)
        action_loader = torch.utils.data.DataLoader(
            train_datasets[0], batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=action_train_sampler,
            collate_fn=data.collate_fn)
        
        background_loader = torch.utils.data.DataLoader(
            train_datasets[1], batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=background_train_sampler,
            collate_fn=data.collate_fn)
        
        color_loader = torch.utils.data.DataLoader(
            train_datasets[2], batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=color_train_sampler,
            collate_fn=data.collate_fn)
        
        # Validation loaders
        action_val_loader = torch.utils.data.DataLoader(
            val_datasets[0], batch_size=(args.val_batch_size or args.batch_size), shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=action_val_sampler,
            collate_fn=data.collate_fn)
        
        background_val_loader = torch.utils.data.DataLoader(
            val_datasets[1], batch_size=(args.val_batch_size or args.batch_size), shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=background_val_sampler,
            collate_fn=data.collate_fn)
        
        color_val_loader = torch.utils.data.DataLoader(
            val_datasets[2], batch_size=(args.val_batch_size or args.batch_size), shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=color_val_sampler,
            collate_fn=data.collate_fn)

    else:
        # 각 카테고리별 DataLoader 생성 (non-distributed 환경)
        action_loader = torch.utils.data.DataLoader(
            train_datasets[0], batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, collate_fn=data.collate_fn)
        
        background_loader = torch.utils.data.DataLoader(
            train_datasets[1], batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, collate_fn=data.collate_fn)
        
        color_loader = torch.utils.data.DataLoader(
            train_datasets[2], batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, collate_fn=data.collate_fn)
        
        # Validation loaders
        action_val_loader = torch.utils.data.DataLoader(
            val_datasets[0], batch_size=(args.val_batch_size or args.batch_size), shuffle=False,
            num_workers=args.workers, pin_memory=True, collate_fn=data.collate_fn)
        
        background_val_loader = torch.utils.data.DataLoader(
            val_datasets[1], batch_size=(args.val_batch_size or args.batch_size), shuffle=False,
            num_workers=args.workers, pin_memory=True, collate_fn=data.collate_fn)
        
        color_val_loader = torch.utils.data.DataLoader(
            val_datasets[2], batch_size=(args.val_batch_size or args.batch_size), shuffle=False,
            num_workers=args.workers, pin_memory=True, collate_fn=data.collate_fn)
        
    train_loaders = {
        'action': action_loader,
        'background': background_loader,
        'color': color_loader
    }

    val_loaders = {
        'action': action_val_loader,
        'background': background_val_loader,
        'color': color_val_loader
    }

    print(f'Created separate loaders for each category:')
    print(f'  Action: {len(train_datasets[0])} train, {len(val_datasets[0])} val')
    print(f'  Background: {len(train_datasets[1])} train, {len(val_datasets[1])} val')
    print(f'  Color: {len(train_datasets[2])} train, {len(val_datasets[2])} val')

    if args.evaluate:
        epoch = 0
        validate.validate(val_loaders, model, tokenizer, criterion, epoch, args)
        return

    for epoch in range(args.start_epoch, args.epochs):
        if epoch == 0:
           validate.validate(val_loaders, model, tokenizer, criterion, epoch-1, args)
        if args.distributed:
            for sampler in train_samplers.values():
                sampler.set_epoch(epoch)

        # train for one epoch
        train(train_loaders, model, tokenizer, criterion, optimizer, epoch, scheduler, args)

        # evaluate on validation set
        eval_score = validate.validate(val_loaders, model, tokenizer, criterion, epoch, args)

        # remember best acc@1 and save checkpoint
        is_best = eval_score > best_score
        best_score = max(eval_score, best_score)
        print("is best? : ", is_best)
        if not args.multiprocessing_distributed or (args.multiprocessing_distributed
            and args.rank % ngpus_per_node == 0):
            print("저장하지?, like swings")
            # Only save non-frozen parameters.
            utils.save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'best_score': best_score,
                'optimizer' : optimizer.state_dict(),
                'scheduler' : scheduler.state_dict()
            }, is_best, os.path.join(args.log_dir, 'ckpt'))
    
def train(train_loaders, model, tokenizer, criterion, optimizer, epoch, scheduler, args):
    ngpus_per_node = torch.cuda.device_count()
    losses = utils.AverageMeter('Loss', ':.4e')
    top1_query_image = utils.AverageMeter('AccCaption@1', ':6.2f')
    top5_query_image = utils.AverageMeter('AccCaption@5', ':6.2f')
    top1_target_image = utils.AverageMeter('AccImage@1', ':6.2f')
    top5_target_image = utils.AverageMeter('AccImage@5', ':6.2f')
    writer = SummaryWriter(args.log_dir)

    # 각 카테고리별 메트릭 추가
    category_metrics = {}
    for category in train_loaders.keys():
        category_metrics[category] = {
            'losses': utils.AverageMeter(f'{category.title()}Loss', ':.4e'),
        }
    
    progress = utils.ProgressMeter(
        args.steps_per_epoch,
        [losses, top1_query_image, top1_target_image],
        prefix="Epoch: [{}]".format(epoch))
    
    # switch to train mode
    model.train()

    # 각 loader의 iterator 생성
    category_iterators = {}
    category_names = list(train_loaders.keys())
    
    for category in category_names:
        category_iterators[category] = iter(train_loaders[category])
    
    current_category_idx = 0

    # 🆕 추가된 디버깅 메트릭들
    debug_metrics = {
        'pos_sim_history': []
    }

    with tqdm(total=args.steps_per_epoch, desc=f"Epoch {epoch}/{args.epochs}", unit="step") as pbar:
        for i in range(args.steps_per_epoch):
            # 라운드로빈 방식으로 카테고리 선택
            current_category = category_names[current_category_idx]
            current_category_idx = (current_category_idx + 1) % len(category_names)
            
            try:
                # 현재 카테고리에서 배치 가져오기
                query_images, target_images, instruction = next(category_iterators[current_category])
            except StopIteration:
                # 현재 카테고리의 데이터가 모두 소진되면 새로운 iterator 생성
                category_iterators[current_category] = iter(train_loaders[current_category])
                query_images, target_images, instruction = next(category_iterators[current_category])
            
            actual_step = epoch * args.steps_per_epoch + i + 1
            
            if torch.cuda.is_available():
                query_images = query_images.cuda(args.gpu, non_blocking=True)
                target_images = target_images.cuda(args.gpu, non_blocking=True)

            if args.precision == 'fp16':
                query_images = query_images.half()
                target_images = target_images.half()
            elif args.precision == 'bf16':
                query_images = query_images.bfloat16()
                target_images = target_images.bfloat16()
                
            loss = 0
            (query_controllable_embs, target_controllable_embs) = model(query_images, target_images, instruction)

            if args.distributed:
                all_query_controllable_embs = [torch.zeros_like(query_controllable_embs) for _ in range(dist.get_world_size())]
                all_target_controllable_embs = [torch.zeros_like(target_controllable_embs) for _ in range(dist.get_world_size())]
                dist.all_gather(all_query_controllable_embs, query_controllable_embs)
                dist.all_gather(all_target_controllable_embs, target_controllable_embs)
                # Overwrite with embeddings produced on this replace, which have the gradient.
                all_query_controllable_embs[dist.get_rank()] = query_controllable_embs
                all_target_controllable_embs[dist.get_rank()] = target_controllable_embs
                query_controllable_embs = torch.cat(all_query_controllable_embs)
                target_controllable_embs = torch.cat(all_target_controllable_embs)
            

            # Cosine similarities
            pos_sim = F.cosine_similarity(query_controllable_embs, target_controllable_embs, dim=1)

            logits_per_query_image = query_controllable_embs @ target_controllable_embs.t()
            logits_per_target_image = logits_per_query_image.t()
            
            query_image_loss = losses_utils.contrastive_loss(logits_per_query_image)
            target_image_loss = losses_utils.contrastive_loss(logits_per_target_image)
            query_image_acc1, query_image_acc5 = losses_utils.contrastive_acc(logits_per_query_image, topk=(1, 5))
            target_image_acc1, target_image_acc5 = losses_utils.contrastive_acc(logits_per_target_image, topk=(1, 5))
            loss = (query_image_loss + target_image_loss) / 2.0
            loss = loss * args.loss_scale
            
            if i == 0:
                print(f'Running loss over logits_per_text.shape = {logits_per_query_image.shape} and logits_per_image.shape = {logits_per_target_image.shape}')
                print(f'Starting with category: {current_category}')
        
            category_metrics[current_category]['losses'].update(loss, query_images.size(0))
            print(query_image_acc1, target_image_acc1)

            # measure accuracy and record loss
            top1_query_image.update(query_image_acc1[0], query_images.size(0))
            top5_query_image.update(query_image_acc5[0], query_images.size(0))
            top1_target_image.update(target_image_acc1[0], query_images.size(0))
            top5_target_image.update(target_image_acc5[0], query_images.size(0))
            
            loss = loss / args.grad_accumulation_steps
            losses.update(loss.item(), query_images.size(0))
            print("총 loss: ", loss)

            # 🆕 디버깅 히스토리 업데이트
            debug_metrics['pos_sim_history'].append(pos_sim.mean().item())
            
            # 🆕 매 100 스텝마다 히스토리 요약
            if i > 0 and i % 100 == 0:
                print(f"Raw positive sim: {F.cosine_similarity(query_controllable_embs, target_controllable_embs).mean():.4f}")
                print(f"Scaled logits range: [{logits_per_query_image.min():.1f}, {logits_per_query_image.max():.1f}]")

                recent_pos_sim = sum(debug_metrics['pos_sim_history'][-100:]) / 100
                
                print(f"\n📊 Last 100 Steps Summary:")
                print(f"     Avg Positive Similarity: {recent_pos_sim:.4f}")

            loss.backward()
            
            # Update weights
            if ((i + 1) % args.grad_accumulation_steps == 0) or (i == args.steps_per_epoch - 1):
                # compute gradient and do SGD step
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                print('=' * 80)
                
            pbar.update(1)  # 현재 진행 상태를 1 증가
            pbar.set_postfix(
                category=current_category,
                loss=f"{loss.item():.4f}",
                pos_sim=f"{pos_sim.mean().item():.4f}",
                query_acc1=f"{query_image_acc1[0].item():.2f}",
            )
            
            if actual_step == 1 or (i + 1) % args.print_freq == 0:
                if args.distributed:
                    losses.all_reduce()
                    top1_query_image.all_reduce()
                    top5_query_image.all_reduce()
                    top1_target_image.all_reduce()
                    top5_target_image.all_reduce()

                progress.display(i + 1)

                writer.add_scalar('train/loss', losses.avg, actual_step)
                writer.add_scalar('train/t2i_top1_acc', top1_query_image.avg, actual_step)
                writer.add_scalar('train/t2i_top5_acc', top5_query_image.avg, actual_step)
                writer.add_scalar('train/i2t_top1_acc', top1_target_image.avg, actual_step)
                writer.add_scalar('train/i2t_top5_acc', top5_target_image.avg, actual_step)

                # 🆕 추가된 TensorBoard 로깅
                writer.add_scalar('debug/positive_similarity', pos_sim.mean(), actual_step)
                
                # 카테고리별 메트릭 로깅
                for cat_name, cat_metrics in category_metrics.items():
                    writer.add_scalar(f'train/{cat_name}_loss', cat_metrics['losses'].avg, actual_step)

                losses.reset()
                top1_query_image.reset()
                top5_query_image.reset()
                top1_target_image.reset()
                top5_target_image.reset()
            
            scheduler.step()
            curr_lr = scheduler.get_last_lr()
            if (actual_step == 1) or (i + 1) % args.print_freq == 0:
                # Write current learning rate to Tensorboard.
                writer.add_scalar('train/lr', curr_lr[0], actual_step)
                
        writer.close()

if __name__ == '__main__':
  main(sys.argv[1:])