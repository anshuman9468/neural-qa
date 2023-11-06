import os
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_name_or_path", type=str, default="Salesforce/codegen-350M-multi")
    parser.add_argument("--merged_model_name", type=str, default="dbpedia/nspm")
    parser.add_argument("--merged_model_name_suffix", type=str, default="merged")
    parser.add_argument("--peft_model_path", type=str, default="/")
    parser.add_argument("--push_to_hub", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda:0")

    return parser.parse_args()


def main():
    args = get_args()
    
    device = torch.device(args.device)
    print(f'Device in use:  {device}')


    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name_or_path,
        return_dict=True,
        torch_dtype=torch.float16 
    ).to(device)

    model = PeftModel.from_pretrained(base_model, args.peft_model_path).to(device)
    model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name_or_path)

    if args.push_to_hub:
        print(f"Saving to hub ...")
        model.push_to_hub(f"{args.merged_model_name}-{args.merged_model_name_suffix}", use_temp_dir=False, private=False)
        tokenizer.push_to_hub(f"{args.merged_model_name}-{args.merged_model_name_suffix}", use_temp_dir=False, private=False)
    else:
        model.save_pretrained(f"{args.merged_model_name}-{args.merged_model_name_suffix}")
        tokenizer.save_pretrained(f"{args.merged_model_name}-{args.merged_model_name_suffix}")
        print(f"Fine-tuned model saved as: {args.base_model_name_or_path}-{args.merged_model_name_suffix}")

    # print(f"output_model_name: {args.merged_model_name}-{args.merged_model_name_suffix}")

if __name__ == "__main__" :
    main()
