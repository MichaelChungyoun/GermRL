import sys
import os
sys.path.append(os.path.abspath(".."))
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from transformers import EsmForProteinFolding, AutoTokenizer
from GermRL.utils import extract_vj_from_anarci_txt, load_trained_progen_model, getBatchSequenceEntropy, imgt_entropy
from GermRL.ComputeLD import findLDGermV3
from pass_at_k import pass_at_k
import logging
import random
import subprocess
import matplotlib.pyplot as plt
import copy
import yaml   
import argparse  
import json
import pickle
from collections import Counter

def setup_logging(log_file: str):
    """
    Setup logging file
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        filemode="w",   
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,  # overwrite old configs
    )
    logging.getLogger().addHandler(logging.StreamHandler())

logger = logging.getLogger(__name__)

class GRPOTrainer:
    """
    GRPO Trainer for antibody sequence generation.

    This class implements a custom GRPO algorithm for training language models to generate
    antibody sequences at high Levenshtein distance (LD) from germline while maintaining
    folding plausibility (pLDDT scores).

    Attributes:
        clip_param (float): Clipping parameter for PPO style gradient policy updates.
        max_grad_norm (float): Maximum gradient normalization for clipping.
        lr (float): Learning rate for the optimizer.
        t (float): Temperature for sampling during generation.
        p (float): Top-p (nucleus) sampling parameter.
        max_length (int): Maximum length of generated sequences.
        steps (int): Number of steps per epoch.
        num_traj (int): Number of trajectories per prompt.
        struct_weight (float): Weight for structural (folding) reward.
        LD_weight (float): Weight for Levenshtein distance (diversity) reward.
        target_thresh_LD (float): Target threshold for LD reward.
        poor_thresh_fold (float): Poor threshold for folding score.
        poor_thresh_lv (float): Poor threshold for LD score, by default set to 0.
        target_thresh_fold (float): Target threshold for folding score.
        device (str): Device for computation.
        output_dir (str): Directory for output files and plots vizualizing training.
        weight_output_dir (str): Directory for saving model weights.
        rewardFunc (str): Reward function type.
        bound_thresh_ld (float): Upper bound for LD in bounded objective.
        thresh_passk (float): Threshold for Pass@1 early stopping.
        flat_penalty (float): Flat penalty for invalid sequences.
        flat_reward (float): Flat reward value.
        entropy_coef (float): Coefficient for entropy loss.
        beta (float): Weight for KL divergence from reference policy.
        model_weights (str): Path to custom model weights.
        num_passk_counter (int): Counter for early stopping based on Pass@1.
        num_updates (int): Number of update iterations per step.
        clip_higher (float): Clip higher parameter.
        anarci_outfile (str): Path for ANARCI output file.
        on_pol (bool): Whether to use on-policy generation (modification 2).
        dataset_prompts (list): List of starting prompts for generation.
        num_prompts_sample (int): Number of prompts to sample per step.
        training_scheme_default (bool): Whether to use default GRPO scheme.
        penalty_strength (float): Strength of RGT penalty.
        RGT (bool): Whether to use Reward-based Germline Targeting.
        track_gpu_memory (bool): Whether to track GPU memory usage.
        tokenizer_folding (AutoTokenizer): Tokenizer for ESMFold.
        model_folding (EsmForProteinFolding): ESMFold model for structure prediction.
        seq_counts_j (Counter): Counter for J gene calls.
        seq_counts_v (Counter): Counter for V gene calls.
        seq_counts_v_per_epoch (Counter): Per-epoch counter for V gene calls.
    """
    def __init__(self, **kwargs):
       
        self.clip_param = kwargs.get("clip_param", 0.2) 
        self.max_grad_norm = kwargs.get("max_grad_norm", 1)
        self.lr = kwargs.get("lr", 0.000001)
        self.t = kwargs.get("t", 1.3)
        self.p = kwargs.get("p", 0.9)
        self.max_length = kwargs.get("max_length", 250)
        self.steps = kwargs.get("steps", 5)
        self.num_traj = kwargs.get("num_traj", 12)
        self.struct_weight = kwargs.get("struct_weight", 1)
        self.LD_weight = kwargs.get("LD_weight", 1)
        self.target_thresh_LD = kwargs.get("target_thresh_LD", 30)
        self.poor_thresh_fold = kwargs.get("poor_thresh_fold", 0.675)
        self.poor_thresh_lv = kwargs.get("poor_thresh_lv", 0)
        self.target_thresh_fold = kwargs.get("target_thresh_fold", 0.75)
        self.device = kwargs.get("device", "cuda")
        self.output_dir = kwargs.get("output_dir", "../output_viz")
        self.weight_output_dir = kwargs.get("weight_output_dir", "../output_weights")
        self.rewardFunc = kwargs.get("reward_function", "Fold_LV_Bound")
        self.bound_thresh_ld = kwargs.get("bound_thresh_ld", None)
        self.thresh_passk = kwargs.get("thresh_passk", 0.80)
        self.flat_penalty = kwargs.get("flat_penalty", -2)
        self.flat_reward = kwargs.get("flat_reward", 1)
        self.entropy_coef = kwargs.get("entropy_coef", 0.03)
        self.ref_coef = kwargs.get("ref_coefficient", 0.01)
        self.model_weights = kwargs.get("model_weights", None)
        self.num_passk_counter = kwargs.get("num_passk_counter", None)
        self.num_updates = kwargs.get("num_updates", 1)
        self.clip_higher = kwargs.get("clip_higher", 0.1)
        self.anarci_outfile = kwargs.get("anarci_outfile", "../anarci_out.txt")
        self.on_pol = kwargs.get("on_pol", True)
        self.dataset_prompts = kwargs.get("dataset_prompts", None) 
        self.num_prompts_sample = kwargs.get("num_prompts_sample", 5)
        self.training_scheme_default = kwargs.get("training_scheme_default", False)
        self.penalty_strength = kwargs.get("penalty_strength", 1)
        self.RGT = kwargs.get("RGT", False)
        self.track_gpu_memory = kwargs.get("track_gpu_memory", False)
        self.tokenizer_folding = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        self.model_folding = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=False)
        self.model_folding.to(self.device)
        self.model_folding.eval()

        os.makedirs(self.weight_output_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        #if self.rewardFunc == 'AbDesign_ESMFold':
        logger.info("prepping ESMfold")
        self.ESMtokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        logger.info("loading tokenizer")
        self.ESMmodel = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
        logger.info("loading ESM model")
        self.ESMmodel.to(self.device)
        self.ESMmodel.esm = self.ESMmodel.esm.half()
        logger.info("set to half")
        torch.backends.cuda.matmul.allow_tf32 = True
        
        self.seq_counts_j = Counter() # Track J calls across all epochs
        self.seq_counts_v = Counter() # Track V calls across all epochs 
        self.seq_counts_v_per_epoch = Counter() # Counter for RGT - reset per epoch

    
    def callESMFold(self, cleaned_seq):
        """
        Compute the pLDDT score for a protein sequence using ESMFold.

        Args:
            cleaned_seq (str): The antibody trajectory.

        Returns:
            float: The mean pLDDT score.
        """
        torch.backends.cuda.matmul.allow_tf32 = True
        logger.info(f"Protein sequence length: {len(cleaned_seq)}")
        
        # Tokenize the sequence
        tokenized_input = self.tokenizer_folding([cleaned_seq], return_tensors="pt", add_special_tokens=False)['input_ids']
        tokenized_input = tokenized_input.to(self.device)

        with torch.no_grad():
            output = self.model_folding(tokenized_input)

        # Extract confidence scores (pLDDT) and mean over all residues
        plddt_scores = output.plddt[0].mean()

        if self.device == 'cuda' and self.track_gpu_memory:
            free_mem, total_mem = torch.cuda.mem_get_info()
            free_mem_gb = free_mem / 1024**3
            logger.info("Free before releasing cache from reward")
            logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")
            
        # cleaneup
        del output, tokenized_input
        torch.cuda.empty_cache()

        if self.device == 'cuda' and self.track_gpu_memory:
            free_mem, total_mem = torch.cuda.mem_get_info()
            free_mem_gb = free_mem / 1024**3
            logger.info("Free after releasing cache from reward")
            logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")

        return plddt_scores.cpu().numpy()
    
    def rewardFunctionESMBound(self, cleaned_seq):
        """
        Compute the reward for a generated antibody sequence based on LD and folding stability.
        The reward combines Levenshtein distance (LD) and pLDDT folding score, with penalties
        for invalid sequences or non-human germline assignments.

        Args:
            cleaned_seq (str): The generated antibody trajectory.

        Returns:
            tuple: (reward, ld, plddt, v_call, j_call, species, prefix_distance_v, cleaned_seq)
        """
        
        # Length edge case
        if len(cleaned_seq) < 100 or len(cleaned_seq) > 180:
            logger.info("Penalize for short or long sequence")
            return self.flat_penalty, -10, 0, "none", "none", "none", -1, "none"
        
        # Non AA token edge case
        if "1" in cleaned_seq or "2" in cleaned_seq or "B" in cleaned_seq or "O" in cleaned_seq or "U" in cleaned_seq or "X" in cleaned_seq or "Z" in cleaned_seq:
            print("Penalize for incorrect sequence structure")
            logger.info(f"Penalize for incorrect sequence structure")
            logger.info(f"-30 reward")
            #return -1, -10, 0
            return self.flat_penalty, -10, 0, "none", "none", "none", -1, "none"
    
        # Human germline edge case
        subprocess.run(
            ["ANARCI", "-i", cleaned_seq, "--outfile", self.anarci_outfile, "--assign_germline"],
            capture_output=True,
        )
        species, v_call, j_call = extract_vj_from_anarci_txt(self.anarci_outfile)

        self.seq_counts_j[j_call] += 1
        self.seq_counts_v[v_call] += 1
        self.seq_counts_v_per_epoch[v_call] += 1

        logger.info(f"Tracking -- species: {species}, v_call: {v_call}, j_call: {j_call}")
        if species != "human":
            logger.info("penalizing for non-human antibody generated")
            lv_score = -5
            fold_score = -5
            ld = -5
            prefix_distance_v = -1
            v_call_seq = 'none'
            plddt = 0

        # All edge cases met
        else: 
            # Find generated LD (lv) and prefix distance from germ V call
            lv_score, v_call_seq, j_call_seq, prefix_distance_v = findLDGermV3(cleaned_seq)
            ld = lv_score

            if prefix_distance_v > 5:
                logger.info("Prefix Grafting needed, fixing prefix deficit")
                prefix = v_call_seq[:prefix_distance_v]
                cleaned_seq = prefix + cleaned_seq
            
            # Get pLDDT of generated sequence 
            plddt = self.callESMFold(cleaned_seq)
            fold_score = plddt

            logger.info(f"Tracking -- LD: {ld}, prefix_distance_v: {prefix_distance_v}, pLDDT: {plddt}")

            # Fold reward
            if fold_score < self.poor_thresh_fold:
                fold_score = -1
            else:
                if fold_score > self.target_thresh_fold:
                    fold_score = self.target_thresh_fold
                
                fold_score = (fold_score/self.target_thresh_fold) 
                
            # LD reward
            if lv_score == None:
                print("Penalize for no germline")
                logger.info(f"Penalize for no germline ")
                lv_score = self.flat_penalty

            else:
                if lv_score < self.poor_thresh_lv:
                    logger.info(f"Target tresh lv: {self.target_thresh_LD}")
                    logger.info(f"Severely penalizing for low lv score")
                    lv_score = (1 - (lv_score/self.target_thresh_LD)) * -1
                
                else:
                    # Bounded LD reward 
                    if self.bound_thresh_ld:
                        logger.info("using bound modification")
                        if lv_score > self.bound_thresh_ld:

                            if lv_score > self.bound_thresh_ld+10:
                                logger.info("severely penalizing for being above bound")
                                lv_score = self.flat_penalty
                            else:
                                # Linear penalty the farther above the bound, the more penalized, with a cap at 10 above the bound where it becomes a flat penalty
                                lv_score = ((self.bound_thresh_ld+10) - lv_score)/10 
                            
                            logger.info(f"above penalty is: {lv_score}")

                        # If LD greater than target thresh LD and less than the the upper bound LD
                        elif lv_score > self.target_thresh_LD:

                            lv_score = 3
                        
                        # If lD is between poor LD thresh (0 default) and target thresh provide linear reward
                        else:
                            lv_score = (lv_score/self.target_thresh_LD)
            
                    # Continue single LD threshold reward
                    else:
                        
                        if lv_score > self.target_thresh_LD:
                            lv_score = self.target_thresh_LD
                        
                        lv_score = (lv_score/self.target_thresh_LD)

        reward = self.LD_weight * lv_score + self.struct_weight * fold_score

        # RGT reward addition 
        if self.RGT and species == "human" and reward > 0:
            logger.info(f"Sequence counts for epoch: {self.seq_counts_v_per_epoch}")
            total = sum(self.seq_counts_v_per_epoch.values())
            num_pop_v = self.seq_counts_v_per_epoch[v_call]
            reduce_factor_v = 1/(1+self.penalty_strength*(num_pop_v/total))
            logger.info(f"Percent of generations for {v_call}: {num_pop_v/total}")
            logger.info(f"Final reduce factor: {reduce_factor_v}")
        
            reward = reward * reduce_factor_v
            

        logger.info(f"LD part reward: {lv_score}, fold reward: {fold_score}")
        logger.info(f"Final reward: {reward}")

        return reward, ld, plddt, v_call, j_call, species, prefix_distance_v, cleaned_seq

    def _plot_per_step(self, running_passk_all_steps, running_entropy_align_step, 
                       running_step_unique_j_all_steps, running_step_unique_v_all_steps):
        """Plot per-step metrics."""
        plt.figure()
        plt.plot(running_passk_all_steps, marker='o')
        plt.title("Pass@1 During Training Per Step")
        plt.xlabel("Step")
        plt.ylabel("Pass@1")
        plt.savefig(self.output_dir + "/per_step_passk_training.png")
        plt.close()

        plt.figure()
        plt.plot(running_entropy_align_step, marker='o')  
        plt.title("Aligned Seq Entropy During Training Per Step")
        plt.xlabel("Step")
        plt.ylabel("Entropy")
        plt.savefig(self.output_dir + "/per_step_entropy_training.png")
        plt.close()

        plt.figure()
        plt.plot(running_step_unique_j_all_steps, color='red', label='Mean Num Unique J Calls')
        plt.plot(running_step_unique_v_all_steps, color='blue', label='Mean Num Unique V Calls')
        plt.title("Num Unique Germline Calls During Step Rollouts")
        plt.xlabel("Step")
        plt.ylabel("Count")
        plt.legend()
        plt.savefig(self.output_dir + "/per_step_Germline_Call_viz.png")
        plt.close()

    def _plot_per_epoch(self, mean_reward_iteration, mean_loss_iteration, mean_passk_iteration,
                        mean_entropy_align_epoch, mean_prefix_grafting_epoch, mean_LD_epoch,
                        mean_unique_j_iteration, mean_unique_v_iteration):
        """Plot per-epoch metrics."""
        fig, axs = plt.subplots(2, 1, figsize=(8, 6))
        axs[0].plot(mean_reward_iteration, label='Rewards', color='blue')
        axs[0].set_title('Mean Reward per Iteration')
        axs[0].set_xlabel('Iteration')
        axs[0].set_ylabel('Mean Reward')
        axs[0].legend()

        axs[1].plot(mean_loss_iteration, label='Loss', color='red')
        axs[1].set_title('Mean Loss per Iteration')
        axs[1].set_xlabel('Iteration')
        axs[1].set_ylabel('Mean Loss')
        axs[1].legend()
        plt.tight_layout()
        plt.savefig(self.output_dir + "/early_stop_plot_viz_combined.png")
        plt.close()

        plt.figure()
        plt.plot(mean_passk_iteration, marker='o')
        plt.title("Pass@1 During Training")
        plt.xlabel("Epoch")
        plt.ylabel("Pass@1")
        plt.savefig(self.output_dir + "/passk_training.png")
        plt.close()

        plt.figure()
        plt.plot(mean_entropy_align_epoch, marker='o')
        plt.title("Entropy During Training")
        plt.xlabel("Epoch")
        plt.ylabel("Mean Entropy")
        plt.savefig(self.output_dir + "/entropy_epoch.png")
        plt.close()

        plt.figure()
        plt.plot(mean_prefix_grafting_epoch, marker='o')
        plt.title("Prefix Grafting During Training")
        plt.xlabel("Epoch")
        plt.ylabel("Mean Prefix Grafting")
        plt.savefig(self.output_dir + "/PG_epoch.png")
        plt.close()

        plt.figure()
        plt.plot(mean_LD_epoch, marker='o')
        plt.title("LD During Training")
        plt.xlabel("Epoch")
        plt.ylabel("Mean LD")
        plt.savefig(self.output_dir + "/LD_epoch.png")
        plt.close()

        plt.figure()
        plt.plot(mean_unique_j_iteration, color='red', label='Mean Num Unique J Calls')
        plt.plot(mean_unique_v_iteration, color='blue', label='Mean Num Unique V Calls')
        plt.title("Num Unique Germline Calls During Step Rollouts Per Epoch")
        plt.xlabel("Epoch")
        plt.ylabel("Count")
        plt.legend()
        plt.savefig(self.output_dir + "/Germline_Call_viz.png")
        plt.close()

    def _save_results(self, mean_passk_iteration, running_passk_all_steps, mean_unique_j_iteration,
                      mean_unique_v_iteration, running_step_unique_j_all_steps, running_step_unique_v_all_steps,
                      mean_entropy_align_epoch, mean_prefix_grafting_epoch, mean_LD_epoch):
        """Save training results to pickle files."""
        with open(self.output_dir + "/passk_values.pkl", "wb") as f:
            pickle.dump(mean_passk_iteration, f)
        
        with open(self.output_dir + "/all_passk_values.pkl", "wb") as f:
            pickle.dump(running_passk_all_steps, f)
        
        with open(self.output_dir + "/j_call_values.pkl", "wb") as f:
            pickle.dump(mean_unique_j_iteration, f)

        with open(self.output_dir + "/v_call_values.pkl", "wb") as f:
            pickle.dump(mean_unique_v_iteration, f)
        
        with open(self.output_dir + "/running_all_j_values.pkl", "wb") as f:
            pickle.dump(running_step_unique_j_all_steps, f)
        
        with open(self.output_dir + "/running_all_v_values.pkl", "wb") as f:
            pickle.dump(running_step_unique_v_all_steps, f)
        
        with open(self.output_dir + "/entropy_values.pkl", "wb") as f:
            pickle.dump(mean_entropy_align_epoch, f)
        
        with open(self.output_dir + "/prefix_grafting.pkl", "wb") as f:
            pickle.dump(mean_prefix_grafting_epoch, f)
        
        with open(self.output_dir + "/LD_tracking.pkl", "wb") as f:
            pickle.dump(mean_LD_epoch, f)

    def trainGRPO(self, GRPO_epochs):
        """
        Train the policy model using GRPO algorithm.

        Args:
            GRPO_epochs (int): Number of training epochs.
        """

        logger.info(f"INITIALIZING POLICY")
        tokenizer = AutoTokenizer.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True) 
        if self.model_weights:
            logger.info("loading custom weights")
            policy, _ = load_trained_progen_model(self.model_weights)
        else:
            logger.info("loading default weights")
            policy = AutoModelForCausalLM.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True) 
        
        if not hasattr(policy.config, "num_hidden_layers"):
            policy.config.num_hidden_layers = policy.config.n_layer

        device = 'cuda'
        policy.to(device)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=self.lr)

        # Lists for metric tracking during tracking
        mean_reward_iteration = []
        mean_loss_iteration = []
        mean_entropy_loss_iteration = []
        mean_passk_iteration = []
        mean_unique_j_iteration = []
        mean_unique_v_iteration = []
        running_passk_all_steps = []
        running_step_unique_v_all_steps = []
        running_step_unique_j_all_steps = []

        mean_step_reward = 0

        thresh_reached_counter_passk = 0 # Pass@k early stop

        # Initialize ref policy from current policy at start of training
        ref_model = copy.deepcopy(policy)
        ref_model.to(device)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False
        
        running_entropy_align_step = []
        mean_entropy_align_epoch = []  
        mean_prefix_grafting_epoch = []
        mean_LD_epoch = []
        
        for iteration in range(GRPO_epochs):

            logger.info(f"=== Starting GRPO Epoch {iteration}/{GRPO_epochs} ===")

            # Tracking metrics 
            step_rewards = []
            step_loss = []
            step_entropy_loss = []
            step_passk = []
            step_unique_v = []
            step_unique_j = []
            entropy_align_step = []
            mean_prefix_grafting_step = []
            mean_LD_step = []

            # Rest counter for RGT at start of each epoch
            if self.RGT:
                self.seq_counts_v_per_epoch = Counter()

            if not self.training_scheme_default:
                logger.info("Using modified GRPO, updating old policy every epoch, not every step!")
                old_policy = copy.deepcopy(policy)
                old_policy.to(device)

            # Step loop within each epoch
            for step in range(self.steps):
                logger.info(f"--- Starting Step {step}/{self.steps} in Epoch {iteration} ---")

                if self.training_scheme_default:
                    logger.info("Using default GRPO, updating old policy every step!")
                    old_policy = copy.deepcopy(policy)
                    old_policy.to(device)

                trajectories = []
                trajectory_rewards = []
                all_advantages = []

                clip_eps = self.clip_param
                successes = 0
                stored_v = set()
                stored_j = set()
                prefix_grafting = 0
                ld_tracker = 0

                gen_traj_v = []
                gen_traj_j = []

                generated_ids_for_step = []
                batch_prompts = random.sample(self.dataset_prompts, self.num_prompts_sample)


                for on, prompt in enumerate(batch_prompts):

                    logger.info(f"doing prompt: {on}, {prompt}")
                    inputs = tokenizer(prompt, return_tensors="pt")
                    input_ids = inputs["input_ids"].to(device)
                    prompt_rewards = []

                    for num in range(self.num_traj):
                        logger.info(f">>> Starting Trajectory {num}/{self.num_traj} in Step {step}, Epoch {iteration}")

                        if device == 'cuda' and self.track_gpu_memory:  # Check every trajectories
                            mem_allocated = torch.cuda.memory_allocated() / 1024**3
                            mem_reserved = torch.cuda.memory_reserved() / 1024**3
                            logger.info(f"GPU Memory - Allocated: {mem_allocated:.2f}GB, Reserved: {mem_reserved:.2f}GB")

                        # Generate trajectories with the old policy following default GRPO or modified GRPO scheme without second modification (off-policy)
                        if self.training_scheme_default or not self.on_pol:
                            logger.info("generating with old policy")
                            gen_out = old_policy.generate(
                                input_ids=input_ids,
                                max_length=self.max_length,
                                do_sample=True,
                                temperature=self.t,
                                top_p=self.p,
                                pad_token_id=tokenizer.eos_token_id,
                                return_dict_in_generate=True,
                                output_scores=True
                            )
                        else:
                            logger.info("generating with new policy")
                            #Generate trajectories with the new policy
                            gen_out = policy.generate(
                                input_ids=input_ids,
                                max_length=self.max_length,
                                do_sample=True,
                                temperature=self.t,
                                top_p=self.p,
                                pad_token_id=tokenizer.eos_token_id,
                                return_dict_in_generate=True,
                                output_scores=True
                            )
                        generated_ids = gen_out.sequences
                        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

                        if len(generated_text) > 2:
                            generated_text = generated_text[1:-1] #remove the "1" and "2"

                        logger.info(f"Finding Reward For Sequence")

                        if self.rewardFunc == "Fold_LV_Bound":
                            # call reward function
                            reward, ld, plddt, v_call, j_call, species, prefix_distance_v, cleaned_seq = self.rewardFunctionESMBound(generated_text)

                            if ld >= 0:
                                ld_tracker += ld
                            
                            gen_traj_v.append(v_call)
                            gen_traj_j.append(j_call)

                            if v_call not in stored_v:
                                stored_v.add(v_call)
                            if j_call not in stored_j:
                                stored_j.add(j_call)

                            # Tracking successful trajectories for pass@k 
                            if self.bound_thresh_ld:
                                if ld >=self.target_thresh_LD and plddt >= self.target_thresh_fold and species == "human" and ld <= self.bound_thresh_ld and prefix_distance_v < 5:
                                    successes += 1
                                    logger.info("success")
                    
                            else:
                                logger.info("no bound")
                                if ld >=self.target_thresh_LD and plddt >= self.target_thresh_fold and species == "human" and prefix_distance_v < 5:
                                    successes += 1
                                    logger.info("success")

                        else:
                            raise ValueError("rewardFunc not available")
                        
                        # Prefix graft if FR1 is  truncated
                        if prefix_distance_v > 5:
                            # Re add the 1 and 2 for ids for ProGen2-OAS model
                            generated_text_special = "1"+ cleaned_seq +"2"
                            generated_ids = tokenizer(generated_text_special, return_tensors="pt")
                            generated_ids = generated_ids["input_ids"].to(device)
                            prefix_grafting += 1
                            
                        # Truncate long generations to prevent OOM errors during probability ratio computation
                        if generated_ids.shape[1] > 180:
                            logger.info("sequence too long, cutting")
                            generated_ids = generated_ids[:, :180]
                            
                            
                        generated_ids_for_step.append(generated_ids)
                        trajectories.append(generated_text)
                        logger.info(f"generated trajectory: {generated_text}")
                        trajectory_rewards.append(reward)

                        with open(self.output_dir + "/seq_counts_j.json", "w") as f:
                            json.dump(self.seq_counts_j, f, indent=4)

                        with open(self.output_dir + "/seq_counts_v.json", "w") as f:
                            json.dump(self.seq_counts_v, f, indent=4)

                        prompt_rewards.append(reward)

                    # Aggregate rewards and compute advantage
                    prompt_rewards = torch.tensor(prompt_rewards, dtype=torch.float32, device=device)
                    adv_mean, adv_std = prompt_rewards.mean(), prompt_rewards.std()
                    advantages_prompt = (prompt_rewards - adv_mean) / (adv_std + 1e-8)
                    all_advantages.append(advantages_prompt)
                
                all_advantages_tensor = torch.cat(all_advantages).detach() 
                logger.info("all advantage tensor shape:")
                logger.info(all_advantages_tensor.shape)
                logger.info(all_advantages_tensor)

                # Clean up generation outputs
                del gen_out
                if device == 'cuda':
                    torch.cuda.empty_cache()

                num_unique_v_call = len(stored_v)
                num_uniqe_j_call = len(stored_j)

                # Store for per-step plots
                step_unique_v.append(num_unique_v_call)
                step_unique_j.append(num_uniqe_j_call)
                running_step_unique_v_all_steps.append(num_unique_v_call)
                running_step_unique_j_all_steps.append(num_uniqe_j_call)

                mean_prefix_grafting = prefix_grafting / (self.num_prompts_sample * self.num_traj)
                mean_ld_tracker = ld_tracker / (self.num_prompts_sample * self.num_traj)

                mean_prefix_grafting_step.append(mean_prefix_grafting)
                mean_LD_step.append(mean_ld_tracker)

                num_gen = self.num_traj * self.num_prompts_sample

                # Per-residue entropy calculation
                aligned = getBatchSequenceEntropy(trajectories)
                entropy_and_freq, mean_entropy = imgt_entropy(aligned)
                running_entropy_align_step.append(mean_entropy)
                entropy_align_step.append(mean_entropy)

                pass1 = pass_at_k(
                    num_total_samples_n=num_gen,
                    num_correct_samples_c=successes,
                    k=1,
                )

                logger.info(f"Pass@1 for Step {step} in Epoch {iteration}: {pass1}")

                step_passk.append(pass1)
                running_passk_all_steps.append(pass1)

                # Per-step plots
                self._plot_per_step(running_passk_all_steps, running_entropy_align_step, 
                                    running_step_unique_j_all_steps, running_step_unique_v_all_steps)

                # Convert rewards to tensor
                trajectory_rewards = torch.tensor(trajectory_rewards, dtype=torch.float32, device=device)
                
                update_loss = []
                update_entropy_loss = []

                # GRPO update loop
                for update_iteration in range(self.num_updates):

                    logger.info(f"On update iteration {update_iteration}")
                    logger.info("starting update")

                    if self.device == 'cuda' and self.track_gpu_memory:
                        free_mem, total_mem = torch.cuda.mem_get_info()
                        free_mem_gb = free_mem / 1024**3
                        logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")
                    
                    all_token_log_probs_new = []
                    all_token_log_probs_old = []
                    all_entropy_update = []
                    all_kls_update = []

                    for generated_ids in generated_ids_for_step: 
                       
                        if self.device == 'cuda' and self.track_gpu_memory:
                            free_mem, total_mem = torch.cuda.mem_get_info()
                            free_mem_gb = free_mem / 1024**3
                            logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")
                        
                        # Remove gradient tracking from old and ref policy (not updating)
                        with torch.no_grad():
                            old_outputs = old_policy(input_ids=generated_ids)
                            ref_outputs = ref_model(input_ids=generated_ids)

                            # Extract and clone old/ref outputs
                            shifted_ids = generated_ids[:, 1:]
                            logits_old = old_outputs.logits[:, :-1, :].clone()
                            logits_ref = ref_outputs.logits[:, :-1, :].clone()
                            del old_outputs, ref_outputs

                        new_outputs = policy(input_ids=generated_ids)
                        logits_new = new_outputs.logits[:, :-1, :]

                        log_probs_new = F.log_softmax(logits_new, dim=-1)
                        log_probs_old = F.log_softmax(logits_old, dim=-1)
                        log_probs_ref = F.log_softmax(logits_ref, dim=-1)

                        token_log_probs_new = log_probs_new.gather(2, shifted_ids.unsqueeze(-1)).squeeze(-1)
                        token_log_probs_old = log_probs_old.gather(2, shifted_ids.unsqueeze(-1)).squeeze(-1)

                        # Compute KL from ref policy
                        kl_per_token = (log_probs_new.exp() * (log_probs_new - log_probs_ref)).sum(dim=-1)
                        kl_mean = kl_per_token.mean()

                        # Compute entropy through Shannon
                        entropy_mean = -(log_probs_new * log_probs_new.exp()).sum(dim=-1).mean()
                        
                        all_token_log_probs_new.append(token_log_probs_new)
                        all_token_log_probs_old.append(token_log_probs_old.detach())
                        all_entropy_update.append(entropy_mean)
                        all_kls_update.append(kl_mean)

                        # Clean Up
                        del new_outputs, logits_new, logits_old, logits_ref
                        del log_probs_new, log_probs_old, log_probs_ref
                        del token_log_probs_old, kl_per_token, shifted_ids  
                        del token_log_probs_new
                        del generated_ids 

                    mean_min_tok_probs_all_traj = []
                    # Probability ratio and clipping from action and states of the generated trajectories
                    for prob_new_seq, prob_old_seq, adv in zip(all_token_log_probs_new, all_token_log_probs_old, all_advantages_tensor):
                        min_tok_probs = []

                        logger.info("getting token probs")
                        if self.device == 'cuda' and self.track_gpu_memory:
                            free_mem, total_mem = torch.cuda.mem_get_info()
                            free_mem_gb = free_mem / 1024**3
                            logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")
                        
                        for tok_prob_new, tok_prob_old in zip(prob_new_seq, prob_old_seq):
                            ratio = torch.exp(tok_prob_new - tok_prob_old)

                            pg_unclipped = ratio * adv
                            pg_clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps + self.clip_higher) * adv
                            
                            min_term = torch.min(pg_unclipped, pg_clipped)
                            min_tok_probs.append(min_term)

                        min_tok_probs = torch.stack(min_tok_probs)
                        mean_min_tok_probs = min_tok_probs.mean()

                        mean_min_tok_probs_all_traj.append(mean_min_tok_probs)
                    
                    if self.device == 'cuda' and self.track_gpu_memory:
                        free_mem, total_mem = torch.cuda.mem_get_info()
                        free_mem_gb = free_mem / 1024**3
                        logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")

                    mean_min_tok_probs_all_traj = torch.stack(mean_min_tok_probs_all_traj)
                    ratio_loss = -mean_min_tok_probs_all_traj.mean()
                    logger.info(f"RATIO LOSS: {ratio_loss.item()}")
                        
                    kl_loss = self.ref_coef * torch.stack(all_kls_update).mean()
                    entropy_loss = - self.entropy_coef * torch.stack(all_entropy_update).mean()
                    logger.info(f"KL LOSS update: {kl_loss.item()}")
                    logger.info(f"ENTROPY loss: {entropy_loss.item()}")
                    
                    loss = ratio_loss + kl_loss + entropy_loss

                    update_loss.append(loss.item())
                    update_entropy_loss.append(entropy_loss.item())

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                    optimizer.step()

                    logger.info(f"Loss: {loss.item():.10f}  RATIO LOSS: {ratio_loss.item():.10f}  KL: {kl_loss.item():.10f}")

                    # Clean up after each update
                    del loss, ratio_loss, kl_loss, entropy_loss
                    del all_token_log_probs_new, all_token_log_probs_old
                    del all_entropy_update, all_kls_update
                    if device == 'cuda':
                        torch.cuda.empty_cache()

                    if self.device == 'cuda' and self.track_gpu_memory:
                        free_mem, total_mem = torch.cuda.mem_get_info()
                        free_mem_gb = free_mem / 1024**3
                        logger.info(f"Free GPU memory: {free_mem_gb:.2f} GB")

                mean_trajectory_reward = trajectory_rewards.mean()
                step_rewards.append(mean_trajectory_reward)
                step_loss.append(np.mean(np.array(update_loss)))
                step_entropy_loss.append(np.mean(np.array(update_entropy_loss)))

            step_rewards = torch.stack(step_rewards)
            mean_step_reward = step_rewards.mean()
            mean_entropy_align_epoch.append(np.mean(entropy_align_step))
            mean_prefix_grafting_epoch.append(np.mean(mean_prefix_grafting_step))
            mean_LD_epoch.append(np.mean(mean_LD_step))

            logger.info(f"=== Mean Reward for Epoch {iteration}: {mean_step_reward.item()} ===")
            
            
            step_unique_j = np.mean(step_unique_j)
            step_unique_v = np.mean(step_unique_v)
            mean_unique_j_iteration.append(step_unique_j)
            mean_unique_v_iteration.append(step_unique_v)

            step_passk = np.mean(step_passk)
            if self.num_passk_counter and step_passk >= self.thresh_passk:
                thresh_reached_counter_passk += 1
                logger.info(f"Pass@1 Treshold Counter: {thresh_reached_counter_passk}")
            
            mean_passk_iteration.append(step_passk)
            logger.info(f"Mean Pass@1 for Epoch {iteration}: {step_passk}")

            mean_reward_iteration.append(mean_step_reward.detach().cpu().numpy())

            mean_step_loss = np.mean(step_loss)
            mean_loss_iteration.append(mean_step_loss)

            mean_step_entropy_loss = np.mean(step_entropy_loss)
            mean_entropy_loss_iteration.append(mean_step_entropy_loss)

            # Per-epoch plots
            self._plot_per_epoch(mean_reward_iteration, mean_loss_iteration, mean_passk_iteration,
                                 mean_entropy_align_epoch, mean_prefix_grafting_epoch, mean_LD_epoch,
                                 mean_unique_j_iteration, mean_unique_v_iteration)

            # Periodically save weights 
            if iteration %10 == 0:
                logger.info("---------------------------------------------------------------------------------------------------")
                logger.info(f"Routine weight saving!")
                self._save_results(mean_passk_iteration, running_passk_all_steps, mean_unique_j_iteration,
                                   mean_unique_v_iteration, running_step_unique_j_all_steps, running_step_unique_v_all_steps,
                                   mean_entropy_align_epoch, mean_prefix_grafting_epoch, mean_LD_epoch)
                policy.save_pretrained(self.weight_output_dir + "/policy_weights")
                logger.info(f"Saved policy weights to {self.weight_output_dir}")
            
                
            policy.save_pretrained(self.weight_output_dir + "/policy_weights")  

            # Early stopping, save weights and plot
            if self.num_passk_counter and thresh_reached_counter_passk == self.num_passk_counter:
                logger.info("---------------------------------------------------------------------------------------------------")
                logger.info(f"Early stopping activated.")
                self._save_results(mean_passk_iteration, running_passk_all_steps, mean_unique_j_iteration,
                                   mean_unique_v_iteration, running_step_unique_j_all_steps, running_step_unique_v_all_steps,
                                   mean_entropy_align_epoch, mean_prefix_grafting_epoch, mean_LD_epoch)
                policy.save_pretrained(self.weight_output_dir + "/policy_weights")
                logger.info(f"Saved final policy weights to {self.weight_output_dir}")
                
                break

        policy.save_pretrained(self.weight_output_dir + "/policy_weights")
        self._save_results(mean_passk_iteration, running_passk_all_steps, mean_unique_j_iteration,
                           mean_unique_v_iteration, running_step_unique_j_all_steps, running_step_unique_v_all_steps,
                           mean_entropy_align_epoch, mean_prefix_grafting_epoch, mean_LD_epoch)
        logger.info(f"Saved final policy weights to {self.weight_output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run GRPOTrainer with YAML config")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Optional path to log file (overrides YAML if provided)")
    args = parser.parse_args()

    # Load YAML config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    log_file = args.log_file
    setup_logging(log_file)

    logging.info(f"STARTING with config: {config}")

    logging.info(f"Torch version: {torch.__version__}")
    logging.info(f"CUDA available:, {torch.cuda.is_available()}")
    logging.info(f"CUDA version (torch):, {torch.version.cuda}")
    logging.info(f"Device count:, {torch.cuda.device_count()}")

    # Trainer initialized from YAML
    trainer = GRPOTrainer(**config)

    GRPO_epochs = config.get("GRPO_epochs", 45)

    trainer.trainGRPO(GRPO_epochs)

if __name__ == "__main__":
    main()