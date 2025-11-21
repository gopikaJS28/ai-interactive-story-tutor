import json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

#
# -----------------------------------------------------------------
# 1. LOAD THE BASE MODEL & TOKENIZER (Standard Method)
# -----------------------------------------------------------------
#
print("--> Step 1: Loading the base model and tokenizer...")

model_name = "unsloth/Phi-3-mini-4k-instruct" # Using the standard model name

# Configuration for 4-bit quantization to save memory
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Load the model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto", # Automatically map model layers to available hardware (CPU/GPU)
)

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
# Set a padding token if one is not already set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("--> Model and tokenizer loaded successfully.\n")

#
# -----------------------------------------------------------------
# 2. PREPARE THE DATASET (No changes here)
# -----------------------------------------------------------------
#
print("--> Step 2: Preparing the dataset...")

with open("rabbit_story_dataset.json", "r") as f:
    story_data = json.load(f)

def format_prompt(example):
    return f"### Input: {example['input']}\n### Output: {example['output']}{tokenizer.eos_token}"

formatted_data = [format_prompt(item) for item in story_data]
dataset = Dataset.from_dict({"text": formatted_data})

print(f"--> Dataset prepared. {len(dataset)} examples loaded.\n")

#
# -----------------------------------------------------------------
# 3. CONFIGURE THE MODEL FOR FINE-TUNING (Standard PEFT/LoRA)
# -----------------------------------------------------------------
#
print("--> Step 3: Configuring the model with LoRA adapters...")

# LoRA configuration
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# Apply LoRA adapters to the model
model = get_peft_model(model, lora_config)
print("--> LoRA configuration applied.\n")
model.print_trainable_parameters()


#
# -----------------------------------------------------------------
# 4. SET UP AND RUN THE TRAINER (Standard Trainer)
# -----------------------------------------------------------------
#
print("--> Step 4: Setting up the SFTTrainer...")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    dataset_text_field="text",
    max_seq_length=1024, # Reduced seq length slightly to save memory on CPU
    tokenizer=tokenizer,
    args=TrainingArguments(
        per_device_train_batch_size=1, # Reduced batch size for CPU
        gradient_accumulation_steps=4,
        warmup_steps=5,
        num_train_epochs=5,
        learning_rate=2e-4,
        fp16=False, # fp16 is not recommended for CPU training
        bf16=False, # bf16 requires specific hardware
        logging_steps=1,
        output_dir="outputs",
        optim="paged_adamw_8bit", # Optimizer that works well with quantization
        save_strategy="epoch",
        save_total_limit=1,
    ),
)
print("--> Trainer is set up. Starting the training process (this may be slow)...")

# Start training
trainer.train()

print("\n\n-- TRAINING COMPLETE --\n")

#
# -----------------------------------------------------------------
# 5. SAVE THE FINAL MODEL (No changes here)
# -----------------------------------------------------------------
#
print("\n--> Step 5: Saving the final trained model...")
trainer.save_model("rabbit_story_model")
tokenizer.save_pretrained("rabbit_story_model")
print("--> Model saved to the 'rabbit_story_model' directory.")