import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import torch
import json
from collections import OrderedDict

def prune_checkpoint(ckpt_path, pruned_output_path, model_args_path):
    """
    학습된 체크포인트에서 필요한 파라미터만 추출하여 저장
    """
    print(f"Loading checkpoint from: {ckpt_path}")
    
    # 모델 arguments 로드
    with open(model_args_path, 'r') as f:
        model_kwargs = json.load(f)
    
    # 체크포인트 로드
    checkpoint = torch.load(ckpt_path, weights_only=False, map_location='cpu')
    
    print(f"Original checkpoint keys: {list(checkpoint.keys())}")
    print(f"Best score: {checkpoint.get('best_score', 'N/A')}")
    
    # 🎯 중요: 학습된 파라미터만 선택 (frozen된 LLM/Vision 모델 제외)
    trainable_prefixes = [
        'model.logit_scale',
        'model.lm.model.embed_tokens.weight',  # 새로 추가된 토큰들
        'model.image_encoding_adapter',
        'model.ret_token_fc',
        'model.cross_attention_fusion'
    ]
    
    # State dict에서 학습된 파라미터만 추출
    stripped_state_dict = {}
    
    for key, value in checkpoint['state_dict'].items():
        # module. prefix 제거 (DistributedDataParallel 대응)
        clean_key = key.replace('module.', '')
        
        # 학습된 파라미터인지 확인
        is_trainable = any(clean_key.startswith(prefix) for prefix in trainable_prefixes)
        
        if is_trainable:
            # 🚨 중요: detach().clone()으로 메모리 안전하게 복사
            stripped_state_dict[clean_key] = value.detach().clone().cpu()
    
    # 정렬된 OrderedDict로 변환
    stripped_state_dict = OrderedDict(sorted(stripped_state_dict.items()))
    
    # 파라미터 개수 계산
    total_params = sum(p.numel() for p in stripped_state_dict.values())
    print(f"\n🎯 Pruned model parameters: {total_params:,}")
    
    # 저장된 파라미터 목록 출력
    print("\n📋 Kept parameters:")
    for key, tensor in stripped_state_dict.items():
        print(f"  ✓ {key}: {tensor.shape} ({tensor.numel():,} params)")
    
    # 🚨 중요: 새로운 체크포인트 구조 생성
    pruned_checkpoint = {
        'state_dict': stripped_state_dict,
        'model_args': model_kwargs,  # 모델 설정 포함
    }
    
    # 원본 정보 보존 (선택적)
    if 'best_score' in checkpoint:
        pruned_checkpoint['training_info'] = {
            'best_score': checkpoint['best_score'],
            'epoch': checkpoint.get('epoch', 'unknown')
        }
    
    # 🔍 검증: 중요한 파라미터들이 포함되었는지 확인
    essential_keys = [
        'model.logit_scale',
        'model.image_encoding_adapter.weight',
        'model.ret_token_fc.0.weight',
        'model.cross_attention_fusion.fusion.0.weight'
    ]
    
    missing_keys = [key for key in essential_keys if key not in stripped_state_dict]
    if missing_keys:
        print(f"\n⚠️  Warning: Missing essential keys: {missing_keys}")
    else:
        print(f"\n✅ All essential parameters found!")
    
    # 저장
    print(f"\n💾 Saving pruned checkpoint to: {pruned_output_path}")
    torch.save(pruned_checkpoint, pruned_output_path)
    
    # 파일 크기 비교
    original_size = os.path.getsize(ckpt_path) / (1024**2)  # MB
    pruned_size = os.path.getsize(pruned_output_path) / (1024**2)  # MB
    
    print(f"\n📊 File size comparison:")
    print(f"  Original: {original_size:.1f} MB")
    print(f"  Pruned: {pruned_size:.1f} MB")
    print(f"  Reduction: {(1 - pruned_size/original_size)*100:.1f}%")
    
    return pruned_checkpoint

if __name__ == '__main__':
    ckpt_path = '/home/kty4119/CR/new_train/ic_llama_runs/test_exp_19/ckpt_best.pth.tar'
    pruned_output_path = '/home/kty4119/CR/new_train/ic_llama_runs/test_exp_19/ckpt_pruned.pth.tar'
    model_args_path = '/home/kty4119/CR/new_train/ic_llama_runs/test_exp_19/model_args.json'
    
    # Pruning 실행
    pruned_checkpoint = prune_checkpoint(ckpt_path, pruned_output_path, model_args_path)
    
    print("\n🎉 Pruning completed successfully!")