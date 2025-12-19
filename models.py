from transformers import ViltProcessor, ViltForQuestionAnswering, LlavaNextProcessor, LlavaNextForConditionalGeneration, \
    PaliGemmaForConditionalGeneration, AutoProcessor, AutoModelForImageTextToText, \
    BlipProcessor, BlipForQuestionAnswering
import torch
import utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- Model Loaders ---------------- #

def load_vilt_model():
    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa", use_fast=True)
    model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa").to(device)
    return processor, model


def load_llava_model(gpu_id=0):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    processor = LlavaNextProcessor.from_pretrained("llava-hf/llama3-llava-next-8b-hf", use_fast=True)
    model = LlavaNextForConditionalGeneration.from_pretrained("llava-hf/llama3-llava-next-8b-hf").to(device)
    return processor, model


def load_pali_model():
    processor = AutoProcessor.from_pretrained("google/paligemma-3b-ft-gqa-224", use_fast=True)
    model = PaliGemmaForConditionalGeneration.from_pretrained("google/paligemma-3b-ft-gqa-224").to(device)
    return processor, model


def load_blip_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base", use_fast=True)
    model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(device)
    return processor, model


# ---------------- Answer Generators ---------------- #

def generate_vilt_answer(img, txt, processor, model):
    encoding = processor(img, txt, return_tensors="pt").to(device)
    outputs = model(**encoding)
    idx = outputs.logits.argmax(-1).item()
    return model.config.id2label[idx]


def get_llava_prompt(G):
    prompt = ""
    sg_text = utils.graph_to_text(G)
    for x in sg_text:
        prompt += x + ' '
    return prompt

    
def generate_llava_answer(img, txt, processor, model):
    conversation = [{
        "role": "user",
        "content": [
            {"type": "text", "text": f"{txt} Give only the answer.\n"},
            {"type": "image", "image": img}
        ]
    }]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=img, text=prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    output = processor.decode(output[0][2:], skip_special_tokens=True)
    output = output.split("assistant\n\n\n")[-1].strip()
    return output

def generate_pali_answer(img, txt, processor, model):
    model_inputs = processor(text="<image>"+txt, images=img, return_tensors="pt").to(model.device)
    input_len = model_inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        generation = model.generate(**model_inputs, max_new_tokens=100, do_sample=False)
        generation = generation[0][input_len:]
    return processor.decode(generation, skip_special_tokens=True)


def generate_blip_answer(img, txt, processor, model):
    inputs = processor(img, txt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs)
    return processor.decode(out[0], skip_special_tokens=True)
