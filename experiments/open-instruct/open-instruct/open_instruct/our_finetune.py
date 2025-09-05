# !/usr/bin/env python
# coding=utf-8
# Copyright 2024 AllenAI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import math
import os
import shutil
import subprocess
import time
from datetime import timedelta
import random
import swanlab

import datasets
import deepspeed
import torch
import transformers
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.logging import get_logger
from accelerate.utils import InitProcessGroupKwargs, set_seed
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    get_scheduler,
)

from open_instruct.model_utils import save_with_accelerate
from open_instruct.utils import (
    ArgumentParserPlus,
    clean_last_n_checkpoints,
    get_last_checkpoint_path,
    is_beaker_job,
    maybe_get_beaker_config,
    upload_metadata_to_hf,
)
from open_instruct.arguments import FlatArguments

from open_instruct.esft import to_esft
from open_instruct.our_dataset_processor import get_encode_function, get_train_val_dataset
from custom_models.olmoe import OlmoeForCausalLM, OlmoeConfig, load_olmoe_state_dict

logger = get_logger(__name__)


def save_gate_parameters_only(accelerator, model, output_dir):
    """
    Save only router (gate) parameters from the model into a .pth file.
    """
    os.makedirs(output_dir, exist_ok=True)

    engine = model                             
    base = accelerator.unwrap_model(model)

    if isinstance(base, PeftModel):
        merged_base = base.merge_and_unload()

        for m_layer, t_layer in zip(
            merged_base.model.layers,
            base.model.model.layers,
        ):
            if hasattr(m_layer.mlp, "gate") and hasattr(t_layer.mlp, "gate"):
                m_layer.mlp.gate.load_state_dict(t_layer.mlp.gate.state_dict())
    else:
        merged_base = base
  
    if isinstance(engine.module, PeftModel):
        target = engine.module.get_base_model()
    else:
        target = engine.module

    target.load_state_dict(merged_base.state_dict(), strict=True)

    full_state = accelerator.get_state_dict(engine)

    if accelerator.is_main_process:
        processed_state = {}
        for k, v in full_state.items():
            if k.startswith("base_model.model.model."):
                k = "model." + k[len("base_model.model.model."):]
            elif k.startswith("base_model.model."):
                k = "model." + k[len("base_model.model."):]
            if k.startswith("model.lm_head."):
                k = "lm_head." + k[len("model.lm_head."):]
            processed_state[k] = v

        cfg = merged_base.config
        fresh = merged_base.__class__(cfg)

        missing, unexpected = fresh.load_state_dict(processed_state, strict=False)
        assert not missing and not unexpected, f"Still mis‑matched keys: {missing or unexpected}"

        gate_params = {}
        for name, param in processed_state.items():
            if "mlp.gate" not in name:
                continue
            if param.numel() == 0:
            
                print(f"[WARN] Skipping empty param: {name}, shape={param.shape}")
                continue
            gate_params[name] = param.cpu()

        torch.save(gate_params, f"{output_dir}/gate.pth")
        print(f"[INFO] Saved {len(gate_params)} gate weights to {output_dir}/gate.pth")

    accelerator.wait_for_everyone()


def swanlab_login():
    with open("swanlab_key", "r") as f:
        api_key = f.read().strip()
    swanlab.login(api_key=api_key)


def set_config_by_args(args: FlatArguments, config: OlmoeConfig):
    if args.moe_mixer_topk is not None:
        config.moe_mixer_topk = args.moe_mixer_topk


def main(args: FlatArguments):
    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment

    # args.run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"
    args.run_name = f"{args.exp_name}__LR{args.learning_rate}_epochs{args.num_train_epochs}_seed{args.seed}__{int(time.time())}"

    if args.debug:
        args.report_to = None
    if args.report_to is not None and "swanlab" in args.report_to:
        swanlab_login()

    if is_beaker_job():
        beaker_config = maybe_get_beaker_config()

    accelerator_log_kwargs = {}

    if args.with_tracking:
        accelerator_log_kwargs["log_with"] = args.report_to
        accelerator_log_kwargs["project_dir"] = args.output_dir

    # if you get timeouts (e.g. due to long tokenization) increase this.
    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=args.timeout))
    dataloader_config = DataLoaderConfiguration(use_seedable_sampler=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_config=dataloader_config,
        **accelerator_log_kwargs,
        kwargs_handlers=[timeout_kwargs],
    )
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    accelerator.wait_for_everyone()

    raw_train_dataset, raw_val_dataset = get_train_val_dataset(
        do_eval=args.do_eval,
        train_file=args.train_file,
        test_file=args.test_file,
        dataset_name=args.dataset_name
    )

    assert args.tokenizer_name is not None
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    # Load pretrained model and tokenizer
    assert args.config_name is not None
    config = OlmoeConfig.from_json_file(args.config_name)
    set_config_by_args(args, config)
    if args.debug:
        config.num_hidden_layers = 3
        args.model_name_or_path = None

    if args.model_type == "olmoe":
        model = OlmoeForCausalLM(config=config)
        if args.model_name_or_path:
            logger.info(f"Loading model from {args.model_name_or_path}")
            load_olmoe_state_dict(model, args.model_name_or_path)

            if args.use_esft:
                adapter_config = json.load(open(f"{args.esft_expert_config_path}"))
                to_esft(model, adapter_config)
        else:
            logger.info("Training new model from scratch")
    else:
        raise ValueError(f"Model type {args.model_type} not supported")

    # We resize the embeddings only when necessary to avoid index errors. If you are creating a model from scratch
    # on a small vocab and want a smaller embedding size, remove this test.
    # gather deepspeed to get "real" embedding size
    embeddings = model.get_input_embeddings()
    with deepspeed.zero.GatheredParameters(embeddings.weight, modifier_rank=None):
        embedding_size = embeddings.weight.shape[0]
    # resize does its own gather
    if len(tokenizer) > embedding_size:
        # pad to multiple for tensor cores.
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
    # update embedding size after resizing for sum loss
    embeddings = model.get_input_embeddings()
    with deepspeed.zero.GatheredParameters(embeddings.weight, modifier_rank=None):
        embedding_size = embeddings.weight.shape[0]

    if args.use_lora:
        if args.use_qlora:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)

        logger.info("Initializing LORA model...")
   
        target_modules = [
            "q_proj",
            "o_proj",
            "v_proj",
            "k_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        print("Apply LoRA to all modules")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
        )
        model = get_peft_model(model, peft_config)

        if args.lora_router == "unfrozen":
            for idx, layer in enumerate(model.model.model.layers):
                if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                    for param in layer.mlp.gate.parameters():
                        param.requires_grad = True
                    print(f"Unfroze router (gate) in layer {idx}")

        trainable_lora = [
            (name, param.shape) for name, param in model.named_parameters()
            if "lora_" in name and param.requires_grad
        ]

        print(f"Trainable LoRA params: {len(trainable_lora)}")

        for name, shape in trainable_lora[:5]:
            print(f"{name}: shape = {shape}")

        model.print_trainable_parameters()

    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    if args.freeze_gate:
        logger.info("start to freeze gate weights of MoE...")
        gate_params_count = 0
        
        for name, param in model.named_parameters():
            if "mlp.gate" in name:
                param.requires_grad = False
                gate_params_count += param.numel()
                logger.info(f"freeze gate weights: {name}")
        
        frozen = [
            (name, param.requires_grad)
            for name, param in model.named_parameters()
            if "mlp.gate" in name
        ]
        logger.info("gate weight status：")
        for name, req in frozen:
            logger.info(f"  {name}: requires_grad={req}")
        
        logger.info(f"have frozen all gate weights, {gate_params_count:,d} in total")

        ### ----------------Preprocessing the datasets ------------------

    train_encode_fn, val_encode_fn = get_encode_function(args.dataset_name, tokenizer, args.max_seq_length)
    
    with accelerator.main_process_first():
        train_dataset = raw_train_dataset.map(
            train_encode_fn,
            batched=False,
            num_proc=args.preprocessing_num_workers,
            load_from_cache_file=not args.overwrite_cache,
            remove_columns=[
                name for name in raw_train_dataset.column_names
                if name not in ["input_ids", "labels", "attention_mask"]
            ],
            desc="Tokenizing and reformatting training data",
        )
        train_dataset.set_format(type="pt")
        train_dataset = train_dataset.filter(lambda example: (example['labels'] != -100).any())

    # Log a few training samples
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")
    

    if args.do_eval:
        with accelerator.main_process_first():
            val_dataset = raw_val_dataset.map(
                val_encode_fn,
                batched=False,
                num_proc=args.preprocessing_num_workers,
                load_from_cache_file=not args.overwrite_cache,
                remove_columns=[
                    name for name in raw_val_dataset.column_names
                    if name not in ["input_ids", "labels", "attention_mask"]
                ],
                desc="Tokenizing and reformatting validation data",
            )
            val_dataset.set_format(type="pt")
            val_dataset = val_dataset.filter(lambda example: (example['labels'] != -100).any())

        # Log a few validation samples
        for index in random.sample(range(len(val_dataset)), min(3, len(val_dataset))):
            logger.info(f"Sample {index} of the validation set: {val_dataset[index]}.")

    # DataLoaders creation:
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest"),
        batch_size=args.per_device_train_batch_size,
    )

    eval_dataloader = None
    if args.do_eval:
        eval_dataloader = DataLoader(
            val_dataset,
            shuffle=False,
            collate_fn=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest"),
            batch_size=args.per_device_eval_batch_size,
        )


    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if args.use_qlora:
        from bitsandbytes.optim import AdamW

        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=args.learning_rate,
            optim_bits=8 if args.use_8bit_optimizer else 32,
            is_paged=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=args.learning_rate,
            fused=args.fused_optimizer,
        )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # Create the learning rate scheduler.
    # Note: the current accelerator.step() calls the .step() of the real scheduler
    # for the `num_processes` times. This is because they assume
    # the user initialize the scheduler with the entire training set.
    # In the case of data parallel training, each process only
    # sees a subset (1/num_processes) of the training set.
    # So each time the process needs to update the lr multiple times so that the total
    # number of updates in the end matches the num_training_steps here.
    # Here we need to set the num_training_steps to either using the
    # entire training set (when epochs is specified) or we need to multiply the
    # num_training_steps by num_processes so that the total number of
    # updates matches the num_training_steps.
    num_training_steps_for_scheduler = (
        args.max_train_steps if overrode_max_train_steps else args.max_train_steps * accelerator.num_processes
    )
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_training_steps=num_training_steps_for_scheduler,
        num_warmup_steps=int(num_training_steps_for_scheduler * args.warmup_ratio),
    )
    # Prepare everything with `accelerator`.
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )

    if args.do_eval:
        eval_dataloader = accelerator.prepare(
            eval_dataloader
        )
    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and str(checkpointing_steps).lower() != "epoch":
        checkpointing_steps = int(checkpointing_steps)


    # 定义评估函数
    def evaluate():
        model.eval()
        losses = []
        
        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                outputs = model(**batch)
            
            loss = outputs.loss
            losses.append(accelerator.gather_for_metrics(loss.repeat(args.per_device_eval_batch_size)))
        
        losses = torch.cat(losses)
        losses = losses[:len(val_dataset)]
        
        try:
            eval_loss = torch.mean(losses)
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")
            
        logger.info(f"Evaluation perplexity: {perplexity} | Evaluation Loss: {eval_loss}")
        
        return eval_loss, perplexity

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"]

        # (Optional) Ai2 internal tracking
        if is_beaker_job():
            experiment_config.update(vars(beaker_config))
        accelerator.init_trackers(
            f"{args.wandb_project_name}",
            experiment_config,
            init_kwargs={
                "swanlab": {
                    "experiment_name": args.run_name,
                }
            },
        )
        swanlab_tracker = accelerator.get_tracker("swanlab")

    # Train! 
    if args.lora_router == "unfrozen":
        print("Check whether router is trainable")
        for name, param in model.named_parameters():
            if "gate" in name and "gate_proj" not in name and param.requires_grad:
                print(name, "is trainable")
    

    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0

    # best_metric = float("inf") if not args.greater_is_better else float("-inf")
    # best_model_checkpoint = None

    # Potentially load in the weights and states from a previous save
    last_checkpoint_path = get_last_checkpoint_path(args)
    if last_checkpoint_path:
        accelerator.print(f"Resumed from checkpoint: {last_checkpoint_path}")
        accelerator.load_state(last_checkpoint_path)
        # Extract `epoch_{i}` or `step_{i}`
        last_checkpoint_path = os.path.basename(last_checkpoint_path)
        training_difference = os.path.splitext(last_checkpoint_path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = int(training_difference.replace("step_", "")) * args.gradient_accumulation_steps
            starting_epoch = resume_step // len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps
            resume_step -= starting_epoch * len(train_dataloader)

    print(f"Starting from epoch {starting_epoch} and step {completed_steps}.")
    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)
    local_total_tokens = torch.tensor(0, dtype=torch.int64, device=accelerator.device)
    total_token_including_padding = torch.tensor(0, dtype=torch.int64, device=accelerator.device)
    start_time = time.time()

    if not args.use_esft and args.do_eval and eval_dataloader is not None:
        logger.info("Start initial evaluation...")
        model.eval()
        initial_eval_loss = 0
        initial_eval_steps = 0
        
        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                outputs = model(**batch)
            
            loss = outputs.loss
            batch_size = batch["input_ids"].shape[0]
            initial_eval_loss += accelerator.gather_for_metrics(loss.repeat(batch_size))
            initial_eval_steps += 1
            
            if step >= 5:
                break
        
        try:
            avg_eval_loss = initial_eval_loss.mean().item() / initial_eval_steps
            initial_perplexity = math.exp(avg_eval_loss)
        except OverflowError:
            initial_perplexity = float("inf")
            
        logger.info(f"Initial evaluation result - Loss: {avg_eval_loss:.4f}, Perplexity: {initial_perplexity:.4f}")

        if args.output_dir is not None:
            initial_output_dir = os.path.join(args.output_dir, "initial_checkpoint")
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                os.makedirs(initial_output_dir, exist_ok=True)
            accelerator.wait_for_everyone()

            save_with_accelerate(
                accelerator=accelerator,
                model=model,
                tokenizer=tokenizer,
                output_dir=initial_output_dir,
                use_lora=args.use_lora
            )
            
            logger.info(f"Initial ckpt saved at {initial_output_dir}")
    

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        train_dataloader.set_epoch(epoch)
        total_loss = 0
        total_aux_loss = 0
        if last_checkpoint_path and resume_step is not None:
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        else:
            active_dataloader = train_dataloader
        for step, batch in enumerate(active_dataloader):
            local_total_tokens += batch["attention_mask"].sum()
            total_token_including_padding += batch["attention_mask"].numel()
            with accelerator.accumulate(model):
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
                # # We keep track of the loss at each logged step
                total_loss += loss.detach().float()
                accelerator.backward(loss)
                # if args.load_balancing_loss:
                #     total_aux_loss += aux_loss.detach().float()
                # clip gradient norm. don't do this with deepspeed
                if accelerator.sync_gradients and args.clip_grad_norm > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1
                if args.logging_steps and completed_steps % args.logging_steps == 0:
                    avg_loss = (
                        accelerator.gather(total_loss).mean().item()
                        / args.gradient_accumulation_steps
                        / args.logging_steps
                    )
                    total_tokens = accelerator.gather(local_total_tokens).sum().item()
                    total_tokens_including_padding = accelerator.gather(total_token_including_padding).sum().item()
                    metrics_to_log = {
                        "learning_rate": lr_scheduler.get_last_lr()[0],
                        "train_loss": avg_loss,
                        "total_tokens": total_tokens,
                        "per_device_tps": total_tokens / accelerator.num_processes / (time.time() - start_time),
                        "total_tokens_including_padding": total_tokens_including_padding,
                        "per_device_tps_including_padding": total_tokens_including_padding
                        / accelerator.num_processes
                        / (time.time() - start_time),
                    }
                    if args.load_balancing_loss:
                        avg_aux_loss = (
                            accelerator.gather(total_aux_loss).mean().item()
                            / args.gradient_accumulation_steps
                            / args.logging_steps
                        )
                        logger.info(
                            f"  Step: {completed_steps}, LR: {lr_scheduler.get_last_lr()[0]}, Loss: {avg_loss}, Aux Loss: {avg_aux_loss}, TPS: {total_tokens / (time.time() - start_time)}"
                        )
                        metrics_to_log["aux_loss"] = avg_aux_loss
                    else:
                        logger.info(
                            f"  Step: {completed_steps}, LR: {lr_scheduler.get_last_lr()[0]}, Loss: {avg_loss}, TPS: {total_tokens / (time.time() - start_time)}"
                        )
            
                    if args.with_tracking:
                        metrics_to_log["epoch"] = completed_steps/len(active_dataloader)

                        accelerator.log(
                            metrics_to_log,
                            step=completed_steps
                        )
                    total_loss = 0
                    total_aux_loss = 0

                if isinstance(checkpointing_steps, int):
                    if completed_steps % checkpointing_steps == 0:
                        output_dir = f"step_{completed_steps}"
                        if args.output_dir is not None:
                            output_dir = os.path.join(args.output_dir, output_dir)
            
                        accelerator.wait_for_everyone()
             
                        save_with_accelerate(
                            accelerator=accelerator,
                            model=model,
                            tokenizer=tokenizer,
                            output_dir=output_dir,
                            use_lora=args.use_lora
                        )

                if completed_steps >= args.max_train_steps:
                    break

        if args.do_eval and eval_dataloader is not None and args.evaluation_strategy == "epoch":
            eval_loss, eval_perplexity = evaluate()
            
            if args.with_tracking:
                accelerator.log(
                    {
                        "eval_loss": eval_loss,
                        "eval_perplexity": eval_perplexity,
                        "epoch": epoch + 1,
                    },
                    step=completed_steps,
                )

        if checkpointing_steps == "epoch":
            output_dir = f"epoch_{epoch}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, output_dir)

            accelerator.wait_for_everyone()

            save_with_accelerate(
                accelerator=accelerator,
                model=model,
                tokenizer=tokenizer,
                output_dir=output_dir,
                use_lora=args.use_lora
            )

    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        
        save_with_accelerate(
            accelerator=accelerator,
            model=model,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            use_lora=args.use_lora
        )

        if args.use_lora and args.lora_router == "unfrozen":
            save_gate_parameters_only(accelerator, model, args.output_dir)
    
    # remove all checkpoints to save space
    if accelerator.is_local_main_process:
        clean_last_n_checkpoints(args.output_dir, keep_last_n_checkpoints=0)

    if (
        args.try_auto_save_to_beaker
        and accelerator.is_main_process
        and is_beaker_job()
        and len(beaker_config.beaker_dataset_id_urls) > 0
        and args.output_dir.rstrip("/") != "/output"
    ):
        shutil.copytree(args.output_dir, "/output", dirs_exist_ok=True)

    if is_beaker_job() and accelerator.is_main_process:
        # dpo script only supports these two options right now for datasets
        if args.dataset_mixer:
            dataset_list = list(args.dataset_mixer.keys())
        elif args.dataset_mixer_list:
            dataset_list = args.dataset_mixer_list[::2]  # even indices
        elif args.dataset_name:
            dataset_list = [args.dataset_name]
        else:
            dataset_list = [args.train_file]
        # mainly just focussing here on what would be useful for the leaderboard.
        metadata_blob = {
            "model_name": args.exp_name,
            "model_type": "sft",
            "datasets": dataset_list,
            "base_model": args.model_name_or_path,
            "swanlab_path": swanlab_tracker.run.get_url(),
            "beaker_experiment": beaker_config.beaker_experiment_url,
            "beaker_datasets": beaker_config.beaker_dataset_id_urls,
        }
        # save metadata to the output directory. then it should also get pushed to HF.
        with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
            json.dump(metadata_blob, f)

        # upload metadata to the dataset if set
        if args.hf_metadata_dataset:
            upload_metadata_to_hf(
                metadata_blob,
                "metadata.json",
                args.hf_metadata_dataset,
                "results/" + args.run_name,  # to match what the auto-evals name as.
            )

        if args.try_launch_beaker_eval_jobs:
            command = f"""\
            python mason.py  \
                --cluster ai2/ganymede-cirrascale ai2/ceres-cirrascale ai2/neptune-cirrascale ai2/saturn-cirrascale ai2/jupiter-cirrascale-2 \
                --priority low \
                --preemptible \
                --budget ai2/allennlp \
                --workspace ai2/tulu-2-improvements \
                --image nathanl/open_instruct_auto \
                --pure_docker_mode \
                --gpus 0 -- python scripts/wait_beaker_dataset_model_upload_then_evaluate_model.py \
                --beaker_workload_id {beaker_config.beaker_workload_id} \
                --upload_to_hf {args.hf_metadata_dataset} \
                --model_name {args.run_name} \
                --run_id {swanlab_tracker.run.get_url()}
            """
            process = subprocess.Popen(["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = process.communicate()
            print(f"Submit jobs after model training is finished - Stdout:\n{stdout.decode()}")
            print(f"Submit jobs after model training is finished - Stderr:\n{stderr.decode()}")
            print(f"Submit jobs after model training is finished - process return code: {process.returncode}")

    accelerator.wait_for_everyone()
    if args.with_tracking:
        accelerator.end_training()


if __name__ == "__main__":
    parser = ArgumentParserPlus((FlatArguments))
    args = parser.parse()
    main(args)