from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from transformers import EsmForProteinFolding, AutoTokenizer
import ast
from collections import Counter
import subprocess
from GermRL.utils import extract_vj_from_anarci_txt, load_trained_progen_model, RunESMFold
from GermRL.compute_ld import findLDGermV3
import json
import os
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

def generate(list_temps, max_length, num_gen, csv_seq, save_json, weight_path, csv_LV_Fold_name_base, json_v_calls, json_j_calls, column_name, json_v_track, json_j_track, top_p_val, logger):
    context = '1'
    tokenizer_folding = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model_folding = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=False)
    model_folding.to('cuda')

    all_LV = []
    all_Fold = []
    for i in range(len(csv_seq)):
        
        if weight_path[i] == "hugohrban/progen2-oas":
            policy = AutoModelForCausalLM.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True) 
            tokenizer = AutoTokenizer.from_pretrained("hugohrban/progen2-oas", trust_remote_code=True) 
        else:
            policy, tokenizer = load_trained_progen_model(weight_path[i])

        logger.info("Generating Sequences")
        logger.info(f"Saving to {csv_seq[i]}")
        gen_seq_pass(list_temps, context, max_length, num_gen, csv_seq[i], save_json[i], policy, tokenizer, top_p_val, logger)
        
        j_seq_counts = Counter()
        v_seq_counts = Counter()
        logger.info("Finding LD and Fold")
        addFoldLD(csv_seq[i], model_folding, tokenizer_folding, csv_LV_Fold_name_base[i], v_seq_counts, j_seq_counts, json_v_calls[i], json_j_calls[i], json_v_track[i], json_j_track[i], logger)
        
        LV_list, Fold_list = extract_lv_fold(csv_LV_Fold_name_base[i], column_name)
        all_LV.append(LV_list)
        all_Fold.append(Fold_list)

def extract_lv_fold(csv_path, column_name):
    df = pd.read_csv(csv_path)

    # Convert string tuples back into Python tuples
    tuples = df[column_name].dropna().apply(ast.literal_eval)

    # Split into separate lists
    lv_list = [lv for lv, fold in tuples]
    fold_list = [fold for lv, fold in tuples]

    return lv_list, fold_list

def addFoldLD(save_csv, model_folding, tokenizer_folding, csv_LV_Fold_name,
              v_seq_call, j_seq_call, json_v_calls, json_j_calls, json_v_track, json_j_track, logger):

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
        logger.info(f"processing column: {column}")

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
                    "/home/lludwig2/main/GRPO_ProGen/anarci_out_eval.txt"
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

def gen_seq_pass(list_temps, context, max_length, num_gen, save_csv, save_json, policy, tokenizer, top_p_val, logger):

    device = 'cuda'
    policy.to(device)

    inputs = tokenizer(context, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    # Write decoded sequences for this temperature as a column

    header = []
    all_gen_all_temp = []
    
    total_num_regenerations = {temp: 0 for temp in list_temps}

    for temp in list_temps:
        header.append(f"temp_{temp}")
        logger.info(f"doing temp {temp}")

        all_gen = []
        for gen in range(num_gen):

            # print every 50 generations
            if gen % 50 == 0:
                logger.info(f"Generating sequence {gen}")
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
        help="Path to model weights file"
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
        help="Num Seq To Gen"
    )

    parser.add_argument(
        "--max_len",
        type=int,
        default=250,
        help="Num Seq To Gen"
    )

    parser.add_argument(
        "--top_p_val",
        type=float,
        default=0.9,
        help="Num Seq To Gen"
    )


    return parser.parse_args()

def main():

    args = parse_args()
    
    # Output destination
    base_path = args.base_path
    weight_path = [args.model_weights]  
    # Number to generate
    num_gen = args.num_gen

    # Temperatures to generate at 
    list_temps = args.temps
    # New column in storing csv for each generation temp
    column_name = "_".join([f"temp_{t}" for t in list_temps])

    # Store generated sequences
    csv_seq = [base_path + '/seq.csv']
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
        logger
    )


if __name__ == "__main__":
    main()