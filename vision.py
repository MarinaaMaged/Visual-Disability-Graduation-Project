import torch
import io
import traceback
from typing import Any
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

class FlorenceViewer:
    def __init__(self):
        print("👁️ Loading Florence-2 Vision Model...")
        
        self.model_id = 'microsoft/Florence-2-base'
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load Model
        # attn_implementation="eager" is safer for older GPUs/CUDA versions
        model_raw: Any = AutoModelForCausalLM.from_pretrained(
            self.model_id, 
            trust_remote_code=True,
            attn_implementation="eager"
        )
        self.model = model_raw.to(self.device).eval()
        
        # 2. Load Processor
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, 
            trust_remote_code=True
        )
        print(f"✅ Florence-2 Ready on {self.device}!")

    def analyze(self, image_bytes: bytes, task_prompt: str = "<CAPTION>"):
        """
        Takes raw image bytes -> Returns text description
        """
        try:
            # 1. Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            # 2. Prepare Inputs
            inputs = self.processor(
                text=task_prompt, 
                images=image, 
                return_tensors="pt"
            )

            # 3. Move to Device
            inputs_on_device = {
                "input_ids": inputs["input_ids"].to(self.device),
                "pixel_values": inputs["pixel_values"].to(self.device)
            }
            if "attention_mask" in inputs:
                inputs_on_device["attention_mask"] = inputs["attention_mask"].to(self.device)

            # 4. Generate Content (ANTI-HALLUCINATION SETTINGS)
            generated_ids = self.model.generate(
                **inputs_on_device,
                max_new_tokens=1024,
    
                num_beams=3,
                early_stopping=True,
                do_sample=False,
                
                # Disable cache to prevent tensor shape errors
                use_cache=False
            )

            # 5. Decode Output
            generated_text = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=False
            )[0]
            
            # 6. Post-Process
            result = self.processor.post_process_generation(
                generated_text, 
                task=task_prompt, 
                image_size=(image.width, image.height)
            )
            
            return result

        except Exception as e:
            print(f"❌ Vision Error: {e}")
            traceback.print_exc()
            return {"error": str(e)}