import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
import torch
from modules import utils
from train_regular.modules import models as models
# from modules import models_llama_ablation as models
from transformers import AutoFeatureExtractor
from PIL import Image
import pickle as pkl
import torch.nn.functional as F
import json
from tqdm import tqdm

class EmbeddingICLIP:
    def __init__(self, image_path_list, emb_output_path):
        self.image_path_list = image_path_list
        self.emb_output_path = emb_output_path
        self.image_processor = AutoFeatureExtractor.from_pretrained('openai/clip-vit-large-patch14')
    

    def extract_embedding(self, device: str = "cuda"):
        print(f"🚀 Starting embedding extraction on {device}")
        
        # Load model checkpoint
        model_dir = '/home/kty4119/CR/new_train/ic_llama_runs/test_exp_19'
        model = models.load_ic(model_dir, mode='embedding')
        output_data = {"paths": [], "embeddings": []}
        
        # 카테고리별 instruction 정의
        categories = {
            "action": "### Instruction: Observe the movements and actions of main objects in the image.",
            "background": "### Instruction: Look up the image's background excluding foreground objects.",
            "color": "### Instruction: Focus on the main object's color in the image."
        }
        
        print(f"📊 Processing {len(self.image_path_list)} images with {len(categories)} categories")
        
        with torch.no_grad():
            # 🔍 첫 번째 이미지로 상세 디버깅
            test_img_path = self.image_path_list[0]
            img = utils.get_image_from_url(test_img_path)
            pixel_values = self.image_processor(
                images=img.convert('RGB'), 
                return_tensors="pt"
            ).pixel_values[0, ...]
            
            print(f"\n🔍 **DEBUGGING with first image: {os.path.basename(test_img_path)}**")
            
            instruction_embeddings = {}
            
            # 각 카테고리별로 instruction embedding 확인
            for category_name, base_instruction in categories.items():
                ret_tokens = ''.join([f'[RET{j}]' for j in range(4)])
                full_instruction = f"{base_instruction}{ret_tokens}"
                
                print(f"\n📝 **Category: {category_name}**")
                print(f"   Instruction: {full_instruction[:50]}...")
                
                # 🔍 1. Instruction embedding 확인
                instruction_embs = model.model.get_instruction_embs(full_instruction)
                instruction_embs_norm = F.normalize(instruction_embs, p=2, dim=1)
                
                print(f"   📊 Instruction embedding:")
                print(f"      Shape: {instruction_embs.shape}")
                print(f"      Mean: {instruction_embs.mean():.6f}")
                print(f"      Std:  {instruction_embs.std():.6f}")
                print(f"      Norm: {instruction_embs.norm():.6f}")
                
                instruction_embeddings[category_name] = instruction_embs_norm
                
                # 🔍 2. Visual embedding (모든 카테고리에서 동일해야 함)
                pixel_values_cuda = pixel_values.to(device="cuda", dtype=torch.float16)
                pixel_values_cuda = pixel_values_cuda[None, ...]
                visual_embs = model.model.get_visual_embs(pixel_values_cuda)
                
                if category_name == "action":  # 첫 번째만 출력
                    print(f"   📊 Visual embedding:")
                    print(f"      Shape: {visual_embs.shape}")
                    print(f"      Mean: {visual_embs.mean():.6f}")
                    print(f"      Std:  {visual_embs.std():.6f}")
                
                # 🔍 3. Cross-attention fusion 결과
                controllable_embs = model.model.cross_attention_fusion(instruction_embs_norm, visual_embs)
                controllable_embs = F.normalize(controllable_embs, p=2, dim=1)
                
                print(f"   📊 Final controllable embedding:")
                print(f"      Shape: {controllable_embs.shape}")
                print(f"      Mean: {controllable_embs.mean():.6f}")
                print(f"      Std:  {controllable_embs.std():.6f}")
                print(f"      Norm: {controllable_embs.norm():.6f}")
            
            # 🔍 4. Instruction embeddings 간 유사도 확인
            print(f"\n🔍 **Instruction Embedding Similarities:**")
            categories_list = list(categories.keys())
            for i, cat1 in enumerate(categories_list):
                for cat2 in categories_list[i+1:]:
                    emb1 = instruction_embeddings[cat1]
                    emb2 = instruction_embeddings[cat2]
                    similarity = torch.cosine_similarity(emb1, emb2, dim=1).item()
                    print(f"   {cat1} vs {cat2}: {similarity:.4f}")
            
            print(f"\n" + "="*60)
            print(f"🎯 **ANALYSIS:**")
            
            # 만약 instruction embeddings이 너무 유사하다면
            action_emb = instruction_embeddings["action"]
            background_emb = instruction_embeddings["background"]
            color_emb = instruction_embeddings["color"]
            
            action_bg_sim = torch.cosine_similarity(action_emb, background_emb, dim=1).item()
            action_color_sim = torch.cosine_similarity(action_emb, color_emb, dim=1).item()
            
            if action_bg_sim > 0.95 and action_color_sim > 0.95:
                print(f"❌ **PROBLEM**: Instruction embeddings are too similar!")
                print(f"   This means the model cannot distinguish between different instructions.")
                print(f"   Possible causes:")
                print(f"   1. RET tokens are not properly learned")
                print(f"   2. Instruction encoder is not working properly")
                print(f"   3. Cross-attention is ignoring instruction information")
            elif action_bg_sim < 0.8 and action_color_sim < 0.8:
                print(f"✅ **GOOD**: Instruction embeddings are sufficiently different!")
                print(f"   The problem might be in cross-attention fusion.")
            else:
                print(f"⚠️  **MODERATE**: Instruction embeddings have moderate similarity.")
                print(f"   This might still cause issues in controllable generation.")
            
            print(f"="*60)

            # 🚨 **핵심 변경**: 카테고리별로 블록 단위로 저장
            category_order = ["action", "background", "color"]  # 리트리벌 코드와 동일한 순서

            for category_idx, category_name in enumerate(category_order):
                base_instruction = categories[category_name]
                ret_tokens = ''.join([f'[RET{j}]' for j in range(4)])
                full_instruction = f"{base_instruction}{ret_tokens}"
                
                print(f"\n🔄 Processing category: {category_name} ({category_idx+1}/{len(category_order)})")
                
                # 해당 카테고리로 모든 이미지 처리
                for img_idx, img_path in enumerate(tqdm(self.image_path_list, desc=f"Processing {category_name}")):
                    try:
                        img = utils.get_image_from_url(img_path)
                        pixel_values = self.image_processor(
                            images=img.convert('RGB'), 
                            return_tensors="pt"
                        ).pixel_values[0, ...]
                        
                        controllable_emb = model.get_controllable_embs(pixel_values, full_instruction)
                        controllable_representation = [tensor.cpu().detach().numpy() for tensor in controllable_emb]
                        
                        # 🚨 로그: 각 카테고리의 첫 3개 이미지만 상세 출력
                        if img_idx < 3:
                            norm = controllable_emb.norm().item()
                            mean = controllable_emb.mean().item()
                            std = controllable_emb.std().item()
                            print(f"📋 Image {img_idx} - {category_name} - Norm: {norm:.4f}, Mean: {mean:.6f}, Std: {std:.6f}")
                        
                        # 🚨 **중요**: 카테고리 정보 없이 이미지 경로만 저장 (기존 리트리벌 코드와 호환)
                        path_with_category = f"{img_path}|{category_name}"
                        output_data["paths"].append(path_with_category)
                        # output_data["paths"].append(img_path)
                        output_data["embeddings"].append(controllable_representation)
                        
                    except Exception as e:
                        print(f"❌ Error processing {img_path} for {category_name}: {e}")
                        continue
        
        # 결과 저장
        os.makedirs(os.path.dirname(self.emb_output_path), exist_ok=True)
        
        with open(self.emb_output_path, "wb") as f:
            pkl.dump(output_data, f)
        
        print(f"✅ Embedding extraction completed!")
        print(f"   📊 Total embeddings: {len(output_data['embeddings'])}")
        print(f"   📁 Output file: {self.emb_output_path}")

if __name__ == "__main__":
    # 🎯 이미지 경로 수집
    folder_100_path = '/home/kty4119/CR/Train/target_set/synthetic_unknown' # real_target_image_test_set, synthetic_new, synthetic_unknown
    # folder_100_path = '/home/kty4119/CR/Train/datasets/results/images'  # query_set/synthetic_new
    
    print(f"🔍 Scanning folder: {folder_100_path}")
    
    image_100_path_list = []
    for filename in os.listdir(folder_100_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):  # 이미지 확장자 필터링
            file_path = os.path.join(folder_100_path, filename)
            if os.path.isfile(file_path):
                image_100_path_list.append(file_path)
    
    print(f"📊 Found {len(image_100_path_list)} images")
    
    if not image_100_path_list:
        print("❌ No images found! Check the folder path.")
        exit(1)
    
    # 🎯 임베딩 추출 실행
    emb_output_path = '/home/kty4119/CR/new_train/ic_llama_runs/test_exp_19/target_synthetic_unknown.pkl' # target_synthetic_new, target_real, target_synthetic_unknown
    
    print(f"🎯 Output path: {emb_output_path}")
    
    embedding_extractor = EmbeddingICLIP(image_100_path_list, emb_output_path)
    embedding_extractor.extract_embedding()
    
    print("🎉 All done!")