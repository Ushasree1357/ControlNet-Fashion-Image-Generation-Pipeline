import torch
from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    AutoencoderKL
)
from PIL import Image
from transformers import CLIPVisionModelWithProjection
from controlnet_aux import OpenposeDetector

# =====================================================
# CONFIG
# =====================================================

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

CONTROLNET_ID = "thibaud/controlnet-openpose-sdxl-1.0"

LORA_PATH = "./fashion_lora.safetensors"

IPADAPTER_PATH = "./ip-adapter_sdxl.bin"

GARMENT_IMAGE = "garment.jpg"
PERSON_IMAGE = "person.jpg"

PROMPT = """
professional fashion photography,
realistic clothing texture,
high detail fabric,
studio lighting,
ultra realistic,
8k fashion editorial
"""

NEGATIVE_PROMPT = """
low quality,
blurry,
deformed hands,
bad anatomy,
extra limbs,
poor clothing fit
"""

# =====================================================
# LOAD CONTROLNET
# =====================================================

controlnet = ControlNetModel.from_pretrained(
    CONTROLNET_ID,
    torch_dtype=torch.float16
)

# =====================================================
# LOAD SDXL PIPELINE
# =====================================================

pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    MODEL_ID,
    controlnet=controlnet,
    torch_dtype=torch.float16,
    variant="fp16"
)

pipe.to("cuda")

# =====================================================
# LOAD LORA
# =====================================================

pipe.load_lora_weights(
    ".",
    weight_name="fashion_lora.safetensors"
)

pipe.fuse_lora()

# =====================================================
# LOAD IP ADAPTER
# =====================================================

pipe.load_ip_adapter(
    "./",
    subfolder="",
    weight_name="ip-adapter_sdxl.bin"
)

# =====================================================
# POSE EXTRACTION
# =====================================================

pose_detector = OpenposeDetector.from_pretrained(
    "lllyasviel/ControlNet"
)

person_img = Image.open(PERSON_IMAGE).convert("RGB")

pose_img = pose_detector(person_img)

# =====================================================
# GARMENT REFERENCE
# =====================================================

garment_img = Image.open(GARMENT_IMAGE).convert("RGB")

pipe.set_ip_adapter_scale(0.8)

# =====================================================
# GENERATION
# =====================================================

result = pipe(
    prompt=PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    image=pose_img,
    ip_adapter_image=garment_img,
    controlnet_conditioning_scale=1.0,
    guidance_scale=7.5,
    num_inference_steps=30,
    height=1024,
    width=768
)

generated = result.images[0]

generated.save("fashion_output.png")

print("Saved fashion_output.png")
