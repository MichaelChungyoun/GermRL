import sys
import os
sys.path.append(os.path.abspath(".."))
from transformers import AutoTokenizer, AutoModelForCausalLM, EsmForProteinFolding
import pandas as pd
from huggingface_hub import hf_hub_download
import ast
from collections import Counter
import subprocess
from GermRL.utils import extract_vj_from_anarci_txt, RunESMFold, load_trained_progen_model_hugging
from GermRL.ComputeLD import findLDGermV3
import json
import logging
import argparse 

def setup_logging(log_file: str):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        filemode="w",   
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,  # overwrite old configs
    )
    logging.getLogger().addHandler(logging.StreamHandler())

def generate(list_temps, max_length, num_gen, csv_seq, save_json, weight_path, csv_LV_Fold_name_base, json_v_calls, json_j_calls, column_name, json_v_track, json_j_track, top_p_val, device, anarci_path, logger):
    """
    Generate antibody sequences using AbLM and evaluate their germline
    similarity, folding confidence, number of regenerations needed for improper sequences and V and J germline calls
    before saving the resulting statistics.

    For each output file, sequences are generated across a range of sampling
    temperatures and evaluated using Levenshtein distance to germline sequences and
    ESMFold confidence scores.

    Args:
        list_temps (list[float]): Sampling temperatures used during sequence generation.
        max_length (int): Maximum sequence length during autoregressive generation.
        num_gen (int): Number of sequences to generate per temperature.
        csv_seq (list[str]): Paths to CSV files where generated sequences are saved.
        save_json (list[str]): Paths to JSON files storing regeneration statistics.
        weight_path (str): Hugging Face repository containing
            policy weights, see README.
        csv_LV_Fold_name_base (list[str]): Output CSV paths for storing LD and
            folding score results.
        json_v_calls (list[str]): Output JSON paths for V-gene call counts.
        json_j_calls (list[str]): Output JSON paths for J-gene call counts.
        column_name (str): Temperature from which generated in result CSVs.
        json_v_track (list[str]): Output JSON paths for tracked germline V-family usage.
        json_j_track (list[str]): Output JSON paths for tracked germline J-family usage.
        top_p_val (float): Top-p (nucleus) sampling threshold.
        device (str): Device used for sequence generation ("cuda").
        anarci_path (str): Path to ANARCI germline assignment intermediate output file.
        logger: Logger object used for progress and status messages.

    Returns:
        None
    """
    
    context = '1'
    tokenizer_folding = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model_folding = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=False)
    model_folding.to('cuda')

    policy = AutoModelForCausalLM.from_pretrained(weight_path, trust_remote_code=True) 
    tokenizer = AutoTokenizer.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True)

    '''
    if weight_path == "hugohrban/progen2-oas":
        policy = AutoModelForCausalLM.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True) 
        tokenizer = AutoTokenizer.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True) 
    else:
        safetensor_weights = hf_hub_download(
            repo_id=f"{weight_path}",
            filename=f"model.safetensors"
        )

        policy, tokenizer = load_trained_progen_model_hugging(safetensor_weights)
    '''
    
    for i in range(len(csv_seq)):
        

        logger.info("Generating Sequences")
        logger.info(f"Saving to {csv_seq[i]}")
        gen_seq_pass(list_temps, context, max_length, num_gen, csv_seq[i], save_json[i], policy, tokenizer, top_p_val, device, logger)
        
        j_seq_counts = Counter()
        v_seq_counts = Counter()
        logger.info("Finding LD and Fold")
        addFoldLD(csv_seq[i], model_folding, tokenizer_folding, csv_LV_Fold_name_base[i], v_seq_counts, j_seq_counts, json_v_calls[i], json_j_calls[i], json_v_track[i], json_j_track[i], device, anarci_path)
        logger.info(f"Saving to {csv_LV_Fold_name_base[i]}")

def addFoldLD(save_csv, model_folding, tokenizer_folding, csv_LV_Fold_name,
              v_seq_call, j_seq_call, json_v_calls, json_j_calls, json_v_track, json_j_track, device, anarci_path):
    
    """
    Compute germline similarity and folding confidence metrics for generated
    antibody sequences.

    Each generated sequence is evaluated using germline assignment, Levenshtein
    distance to the nearest germline sequence, and ESMFold structural confidence.
    Results are stored as paired (LD, Fold) values and germline gene usage
    statistics are written to JSON files.

    Args:
        save_csv (str): CSV file containing generated antibody sequences.
        model_folding: Pretrained ESMFold model used for structure prediction.
        tokenizer_folding: Tokenizer associated with the ESMFold model.
        csv_LV_Fold_name (str): Output CSV file containing paired (LD, Fold)
            results.
        v_seq_call (dict): Dictionary used to count V-gene assignments.
        j_seq_call (dict): Dictionary used to count J-gene assignments.
        json_v_calls (str): Output JSON file for per-column V-gene counts.
        json_j_calls (str): Output JSON file for per-column J-gene counts.
        json_v_track (str): Output JSON file tracking human germline V-family
            usage.
        json_j_track (str): Output JSON file tracking human germline J-family
            usage.
        device (str): Device used for ESMFold inference.
        anarci_path (str): Path to ANARCI germline assignment output intermediate fiel.

    Returns:
        None
    """

    model_folding.to(device)

    df = pd.read_csv(save_csv)
    labels = list(df.columns)
    device = 'cuda'
    
    # Germline gene name tracking
    V_call_track = {}
    J_call_track = {}

    # Germline gene sequence call tracking
    all_v_calls = {}
    all_j_calls = {}

    # store LD and Fold scores
    all_lv = []
    all_fold = []

    for column in df.columns:

        # Reset per-column counts
        v_seq_call.clear()
        j_seq_call.clear()

        lv_column = []
        fold_column = []

        col_values = df[column].tolist()

        for num, seq in enumerate(col_values):
            cleaned_seq = seq[1:-1] # Remove start and stop token

            if any(x in cleaned_seq for x in ["1","2","B","O","U","X","Z"]):
                lv_score = -10
                v_seq_call["none"] += 1
                j_seq_call["none"] += 1
                fold_score = 0.0
            else:
                lv_score, v_call, j_call, prefix_distance_v = findLDGermV3(cleaned_seq)
                v_seq_call[v_call] += 1
                j_seq_call[j_call] += 1

                subprocess.run(
                    ["ANARCI", "-i", cleaned_seq, "--outfile", "/home/lludwig2/main/GRPO_ProGen/anarci_out_eval.txt", "--assign_germline"],
                    capture_output=True,
                )
                species, v_call_name, j_call_name = extract_vj_from_anarci_txt(
                    anarci_path
                )

                if lv_score == -10 or species != "human":
                    lv_score = -10
                else:
                    j_key = j_call_name[:5]
                    v_key = v_call_name[:5]

                    J_call_track[j_key] = J_call_track.get(j_key, 0) + 1
                    V_call_track[v_key] = V_call_track.get(v_key, 0) + 1

                if len(cleaned_seq) > 80 and len(cleaned_seq) < 200:
                    fold_score = RunESMFold(
                        cleaned_seq,
                        tokenizer_folding,
                        model_folding,
                        device='cuda'
                    )

                else:
                    fold_score = 0.0

            lv_column.append(lv_score)

            if isinstance(fold_score, float):
                fold_column.append(fold_score)
            else:
                fold_column.append(fold_score.item())

        all_lv.append(lv_column)
        all_fold.append(fold_column)

        all_v_calls[column] = dict(v_seq_call)
        all_j_calls[column] = dict(j_seq_call)

    # Create dataframe of LV + Fold results
    results = {}
    for i, column in enumerate(labels):
        results[column] = list(zip(all_lv[i], all_fold[i]))

    df_out = pd.DataFrame(results)
    df_out.to_csv(csv_LV_Fold_name, index=False)

    with open(json_v_calls, "w") as f:
        json.dump(all_v_calls, f, indent=4)

    with open(json_j_calls, "w") as f:
        json.dump(all_j_calls, f, indent=4)

    with open(json_j_track, "w") as f:
        json.dump(J_call_track, f, indent=4)

    with open(json_v_track, "w") as f:
        json.dump(V_call_track, f, indent=4)

def gen_seq_pass(list_temps, context, max_length, num_gen, save_csv, save_json, policy, tokenizer, top_p_val, device, logger):

    """
    Generate antibody sequences across multiple sampling temperatures and save
    the results.

    Sequences are generated autoregressively using nucleus sampling. Invalid
    sequences containing non-standard amino acid tokens or failing length
    requirements are discarded and regenerated. Generated sequences are stored
    in a CSV file, while regeneration counts are saved to JSON.

    Args:
        list_temps (list[float]): Sampling temperatures used during generation.
        context (str): Initial prompt token provided to the language model ("1" for open-ended generation by default).
        max_length (int): Maximum generated sequence length.
        num_gen (int): Number of sequences generated per temperature.
        save_csv (str): Output CSV file containing generated sequences.
        save_json (str): Output JSON file containing regeneration counts.
        policy: Autoregressive language model used for sequence generation.
        tokenizer: Tokenizer associated with the policy model.
        top_p_val (float): Top-p (nucleus) sampling threshold.
        device (str): Device used for model inference ("cud").
        logger: Logger object used for progress and status messages.

    Returns:
        None
    """

    
    policy.to(device)

    inputs = tokenizer(context, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    # Write decoded sequences for a set temperature as a df column

    header = []
    all_gen_all_temp = []
    
    total_num_regenerations = {temp: 0 for temp in list_temps}

    for temp in list_temps:
        header.append(f"temp_{temp}")
        logger.info(f"Doing Temp {temp}")

        all_gen = []
        for gen in range(num_gen):

            # print every 50 generations
            if gen % 50 == 0:
                logger.info(f"Generating Sequence Num {gen}")
            while True:
                gen_out = policy.generate(
                    input_ids=input_ids,
                    max_length=max_length,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p_val,
                    pad_token_id=tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True
                )
                # store outputs in csv file where ach column is a different temperature
                sequences = gen_out.sequences
                
                decoded_sequence = tokenizer.decode(sequences[0], skip_special_tokens=True)
                if len(decoded_sequence[1:-1]) >= 100 and '1' not in decoded_sequence[1:-1] and '2' not in decoded_sequence[1:-1] and 'X' not in decoded_sequence[1:-1] and 'Z' not in decoded_sequence[1:-1] and 'B' not in decoded_sequence[1:-1] and 'O' not in decoded_sequence[1:-1] and 'U' not in decoded_sequence[1:-1]:
                    break
                else:
                    logger.info("Regenerating sequence...")
                    total_num_regenerations[temp] += 1

            all_gen.append(decoded_sequence)

        all_gen_all_temp.append(all_gen)
    
    all_gen_all_temp.insert(0, header)

    columns = all_gen_all_temp[1:]
    header = all_gen_all_temp[0]
    df = pd.DataFrame(list(zip(*columns)), columns=header)
    logger.info(f"saving to {save_csv}")
    df.to_csv(save_csv, index=False)

    # save num_regenerations needed
    with open(save_json, "w") as f:
        json.dump(total_num_regenerations, f, indent=4)
    
def parse_args():
    parser = argparse.ArgumentParser(description="Run antibody generation pipeline")

    parser.add_argument(
        "--base_path",
        type=str,
        required=True,
        help="Base directory path for input/output files"
    )

    parser.add_argument(
        "--model_weights",
        type=str,
        required=True,
        help="Path to model weights file"
    )

    parser.add_argument(
        "--logger_file",
        type=str,
        required=True,
        help="Path to logger file for output tracking"
    )

    parser.add_argument(
        "--temps",
        type=float,
        nargs="+",   # allows multiple values
        required=True,
        help="List of temperatures (e.g., --temps 0.8 1.0 1.2)"
    )

    parser.add_argument(
        "--num_gen",
        type=int,
        required=True,
        help="Num seq to gen"
    )

    parser.add_argument(
        "--max_len",
        type=int,
        default=250,
        help="Max len of generations"
    )

    parser.add_argument(
        "--top_p_val",
        type=float,
        default=0.9,
        help="Nucleus sampling"
    )

    parser.add_argument(
        "--device",
        type=str,
        default='cuda',
        help="Device to use"
    )

    parser.add_argument(
        "--anarci_path",
        type=str,
        default='anarci_out.txt',
        help="Intermediate outfile for ANARCI"
    )


    return parser.parse_args()

def main():

    args = parse_args()
    
    # Output destination
    base_path = args.base_path
    weight_path = args.model_weights
    
    num_gen = args.num_gen

    # Temperatures to generate at 
    list_temps = args.temps
    # New column in storing csv for each generation temp
    column_name = "_".join([f"temp_{t}" for t in list_temps])

    # Store generated sequences
    csv_seq = [base_path + '/seq.csv']
    os.makedirs(base_path, exist_ok=True)

    # Store generated sequences LD and fold
    csv_LV_Fold_name_base = [base_path + '/LV_Fold.csv']

    # Store germline call seqs and gene names
    json_v_calls = [base_path + '/v_calls.json']
    json_j_calls = [base_path + '/j_calls.json']
    json_v_track = [base_path + '/v_track.json']
    json_j_track = [base_path + '/j_track.json']

    # Track number of regenerations needed (ie. instant stop token generation)
    save_json = [base_path + '/seq_num_redo.json']

    max_length = args.max_len
    top_p_val = args.top_p_val
    device = args.device
    anarci_path = args.anarci_path

    logger = logging.getLogger(__name__)
    setup_logging(args.logger_file)
    
    # Generate function
    generate(
        list_temps,
        max_length,
        num_gen,
        csv_seq,
        save_json,
        weight_path,
        csv_LV_Fold_name_base,
        json_v_calls,
        json_j_calls,
        column_name,
        json_v_track,
        json_j_track,
        top_p_val,
        device,
        anarci_path,
        logger
    )


if __name__ == "__main__":
    main()