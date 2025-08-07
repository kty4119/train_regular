import collections
from PIL import Image
import time
import tqdm
import torch.nn.functional as F
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from modules import loss as losses_utils
from modules import utils


def validate(val_loaders, model, tokenizer, criterion, epoch, args):
    ngpus_per_node = torch.cuda.device_count()
    writer = SummaryWriter(args.log_dir)
    actual_step = (epoch + 1) * args.steps_per_epoch

    def run_validate(loaders_dict, base_progress=0):
        with torch.no_grad():
            end = time.time()
            
            # 모든 카테고리의 데이터를 합쳐서 하나의 리스트로 만들기
            all_batches = []
            for category_name, loader in loaders_dict.items():
                for batch_data in loader:
                    all_batches.append((category_name, batch_data))

            # 🆕 Validation 디버깅 메트릭
            val_debug_metrics = {
                'pos_sims': []
            }
            
            # 반복 돌기 전에 값을 미리 초기화
            for i, (current_category, batch_data) in tqdm.tqdm(enumerate(all_batches), position=0, total=len(all_batches), desc="Validating all categories"):
                query_images, target_images, instruction = batch_data
                i = base_progress + i

                if torch.cuda.is_available():
                    query_images = query_images.cuda()
                    target_images = target_images.cuda()

                if args.precision == 'fp16':
                    query_images = query_images.half()
                    target_images = target_images.half()
                elif args.precision == 'bf16':
                    query_images = query_images.bfloat16()
                    target_images = target_images.bfloat16()
                    
                loss = 0
                (query_controllable_embs, target_controllable_embs) = model(query_images, target_images, instruction)  # (N, T, C)

                if args.distributed:
                    original_query_controllable_embs = torch.clone(query_controllable_embs)
                    all_query_controllable_embs = [torch.zeros_like(query_controllable_embs) for _ in range(dist.get_world_size())]
                    all_target_controllable_embs = [torch.zeros_like(target_controllable_embs) for _ in range(dist.get_world_size())]
                    dist.all_gather(all_query_controllable_embs, query_controllable_embs)
                    dist.all_gather(all_target_controllable_embs, target_controllable_embs)
                    # Overwrite with embeddings produced on this replace, which have the gradient.
                    all_query_controllable_embs[dist.get_rank()] = query_controllable_embs
                    all_target_controllable_embs[dist.get_rank()] = target_controllable_embs
                    query_controllable_embs = torch.cat(all_query_controllable_embs)
                    target_controllable_embs = torch.cat(all_target_controllable_embs)
                    start_idx = args.rank * query_images.shape[0]
                    end_idx = start_idx + query_images.shape[0]
                    assert torch.all(query_controllable_embs[start_idx:end_idx] == original_query_controllable_embs), args.rank

                # 🆕 디버깅용 cosine similarity 계산 (GPU에서)
                pos_sim = F.cosine_similarity(query_controllable_embs, target_controllable_embs, dim=1)
                
                # 디버깅 메트릭 저장
                val_debug_metrics['pos_sims'].append(pos_sim.mean().item())
                
                query_controllable_embs = query_controllable_embs.cpu()
                target_controllable_embs = target_controllable_embs.cpu()
                logits_per_query_image = query_controllable_embs @ target_controllable_embs.t()
                logits_per_target_image = logits_per_query_image.t()
                
                query_image_loss = losses_utils.contrastive_loss(logits_per_query_image)
                target_image_loss = losses_utils.contrastive_loss(logits_per_target_image)
                query_image_acc1, query_image_acc5 = losses_utils.contrastive_acc(logits_per_query_image, topk=(1, 5))
                target_image_acc1, target_image_acc5 = losses_utils.contrastive_acc(logits_per_target_image, topk=(1, 5))
                contrastive_loss = (query_image_loss + target_image_loss) / 2.0
                loss += args.loss_scale * contrastive_loss

                # 🆕 매 50번째 배치마다 디버깅 정보 출력
                if i % 50 == 0 and i > 0:
                    print(f"\n🔍 Validation Debug (Batch {i}):")
                    print(f"   Category: {current_category}")
                    print(f"   Pos Similarity: {pos_sim.mean():.4f}")
                    print(f"   Contrastive Loss: {contrastive_loss:.4f}")

                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()
                losses.update(loss.item(), query_images.size(0))
                top1_query_image.update(query_image_acc1.item(), logits_per_query_image.size(0))
                top5_query_image.update(query_image_acc5.item(), logits_per_query_image.size(0))
                top1_target_image.update(target_image_acc1.item(), logits_per_query_image.size(0))
                top5_target_image.update(target_image_acc5.item(), logits_per_query_image.size(0))
                
                # 카테고리별 메트릭 업데이트
                category_metrics[current_category]['batch_time'].update(time.time() - end)
                category_metrics[current_category]['losses'].update(loss.item(), query_images.size(0))
                category_metrics[current_category]['top1_query_image'].update(query_image_acc1.item(), logits_per_query_image.size(0))
                category_metrics[current_category]['top5_query_image'].update(query_image_acc5.item(), logits_per_query_image.size(0))
                category_metrics[current_category]['top1_target_image'].update(target_image_acc1.item(), logits_per_query_image.size(0))
                category_metrics[current_category]['top5_target_image'].update(target_image_acc5.item(), logits_per_query_image.size(0))

                if i % args.print_freq == 0:
                    progress.display(i + 1)

                if hasattr(args, 'val_steps_per_epoch') and i == args.val_steps_per_epoch - 1:
                    break
            
            # 🆕 Validation 디버깅 요약 출력
            if val_debug_metrics['pos_sims']:
                avg_pos_sim = sum(val_debug_metrics['pos_sims']) / len(val_debug_metrics['pos_sims'])
                
                print(f"\n📊 Validation Summary:")
                print(f"   Overall Pos Similarity: {avg_pos_sim:.4f}")

    # 전체 메트릭 초기화
    batch_time = utils.AverageMeter('Time', ':6.3f', utils.Summary.AVERAGE)
    losses = utils.AverageMeter('Losses', ':.4e', utils.Summary.AVERAGE)
    top1_query_image = utils.AverageMeter('CaptionAcc@1', ':6.2f', utils.Summary.AVERAGE)
    top5_query_image = utils.AverageMeter('CaptionAcc@5', ':6.2f', utils.Summary.AVERAGE)
    top1_target_image = utils.AverageMeter('ImageAcc@1', ':6.2f', utils.Summary.AVERAGE)
    top5_target_image = utils.AverageMeter('ImageAcc@5', ':6.2f', utils.Summary.AVERAGE)

    # 카테고리별 메트릭 초기화
    category_metrics = {}
    for category_name in val_loaders.keys():
        category_metrics[category_name] = {
            'batch_time': utils.AverageMeter(f'{category_name.title()}Time', ':6.3f', utils.Summary.AVERAGE),
            'losses': utils.AverageMeter(f'{category_name.title()}Losses', ':.4e', utils.Summary.AVERAGE),
            'top1_query_image': utils.AverageMeter(f'{category_name.title()}CaptionAcc@1', ':6.2f', utils.Summary.AVERAGE),
            'top5_query_image': utils.AverageMeter(f'{category_name.title()}CaptionAcc@5', ':6.2f', utils.Summary.AVERAGE),
            'top1_target_image': utils.AverageMeter(f'{category_name.title()}ImageAcc@1', ':6.2f', utils.Summary.AVERAGE),
            'top5_target_image': utils.AverageMeter(f'{category_name.title()}ImageAcc@5', ':6.2f', utils.Summary.AVERAGE),
        }

    # 전체 배치 수 계산
    total_batches = sum(len(loader) for loader in val_loaders.values())
    
    progress = utils.ProgressMeter(
        total_batches + (args.distributed and any(len(loader.sampler) * args.world_size < len(loader.dataset) for loader in val_loaders.values())),
        [batch_time, losses, top1_query_image, top5_query_image, top1_target_image, top5_target_image],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    run_validate(val_loaders)
    
    if args.distributed:
        batch_time.all_reduce()
        losses.all_reduce()
        top1_query_image.all_reduce()
        top5_query_image.all_reduce()
        top1_target_image.all_reduce()
        top5_target_image.all_reduce()
        
        # 카테고리별 메트릭도 all_reduce
        for category_name, metrics in category_metrics.items():
            for metric in metrics.values():
                metric.all_reduce()

    progress.display_summary()

    # 전체 validation 결과 로깅
    writer.add_scalar('val/total_secs_per_batch', batch_time.avg, actual_step)
    writer.add_scalar('val/losses', losses.avg, actual_step)
    writer.add_scalar('val/t2i_top1_acc', top1_query_image.avg, actual_step)
    writer.add_scalar('val/t2i_top5_acc', top5_query_image.avg, actual_step)
    writer.add_scalar('val/i2t_top1_acc', top1_target_image.avg, actual_step)
    writer.add_scalar('val/i2t_top5_acc', top5_target_image.avg, actual_step)
    writer.add_scalar('val/top1_acc', (top1_query_image.avg + top5_query_image.avg) / 2.0, actual_step)
    writer.add_scalar('val/top5_acc', (top1_target_image.avg + top5_target_image.avg) / 2.0, actual_step)

    # 카테고리별 validation 결과 로깅
    category_scores = {}
    for category_name, metrics in category_metrics.items():
        prefix = f'val_{category_name}'
        writer.add_scalar(f'{prefix}/total_secs_per_batch', metrics['batch_time'].avg, actual_step)
        writer.add_scalar(f'{prefix}/losses', metrics['losses'].avg, actual_step)
        writer.add_scalar(f'{prefix}/t2i_top1_acc', metrics['top1_query_image'].avg, actual_step)
        writer.add_scalar(f'{prefix}/t2i_top5_acc', metrics['top5_query_image'].avg, actual_step)
        writer.add_scalar(f'{prefix}/i2t_top1_acc', metrics['top1_target_image'].avg, actual_step)
        writer.add_scalar(f'{prefix}/i2t_top5_acc', metrics['top5_target_image'].avg, actual_step)
        writer.add_scalar(f'{prefix}/top1_acc', (metrics['top1_query_image'].avg + metrics['top5_query_image'].avg) / 2.0, actual_step)
        writer.add_scalar(f'{prefix}/top5_acc', (metrics['top1_target_image'].avg + metrics['top5_target_image'].avg) / 2.0, actual_step)
        
        # 카테고리별 스코어 계산 (checkpoint 저장용)
        category_scores[category_name] = (metrics['top1_query_image'].avg + metrics['top1_target_image'].avg) / 2

    writer.close()

    # 전체 평균 스코어 출력 (디버깅용)
    print(f"\n=== Validation Results ===")
    print(f"Overall score: {(top1_query_image.avg + top1_target_image.avg) / 2:.4f}")
    for category_name, score in category_scores.items():
        print(f"{category_name.title()} score: {score:.4f}")

    # Use top1 accuracy as the metric for keeping the best checkpoint.
    return (top1_query_image.avg + top1_target_image.avg) / 2