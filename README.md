# GermRL

GermRL is a reinforcement learning framework for training language models to alleviate the Germline Bias in autoregressive antibody language models. It implements a custom GRPO (Generalized Reward-based Policy Optimization) algorithm tailored for antibody sequence generation.

## Features

- **GRPO Training**: Modified implementation of GRPO for antibody sequence optimization
- **Reward System**: Levenshtein distance (single and bounded threshold) and ESMFold pLDDT
- **ProGen2-OAS Base Model**: Built on top of the ProGen2-OAS antibody language model

## Installation

### Environment Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/GermRL.git
cd GermRL
```

2. Create the conda environment using the provided environment file:
```bash
conda env create -f environment.yaml
conda activate RL_env
```

## Usage

### Training

To train a GermRL model:

1. Prepare a YAML configuration file (see `train/LD5_training.yaml` for an example)

2. Run the training script (using example config provided: LD5_training.yaml):
```bash
python train/GermRL_train.py --config train/LD5_training.yaml
```

#### Configuration Parameters

Key parameters in the YAML config:

- `output_dir`: str. Directory for training visualizations and logs
- `weight_output_dir`: str. Directory to save model checkpoints
- `anarci_outfile`: str. File path to store intermediate ANARCI results
- `log_file`: str. File path to logging file
- `lr`: float. Learning rate
- `t`: float. Temperature for ProGen2-OAS sampling
- `p`: float. ProGen2-OAS Top-p (nucleus) sampling parameter
- `GRPO_epochs`: int. Number of training epochs
- `target_thresh_LD`: int. Target Levenshtein Distance threshold
- `target_thresh_fold`: float. Target pLDDT threshold
- `num_traj`: int. Number of trajectories to generate per training step
- `steps`: int. Number of steps per epoch
- `num_updates`: int. Number of update iterations per step (default is 1)
- `ref_coef`: float. Weight assigned to the KL penalty from reference policy
- `entropy_coef`: float. Weight assigned to the entropy penalty 
- `clip_higher`: float. Increase to upper clipping parameter
- `dataset_prompts`: list[str]. Prompts to sample during GRPO, for ProGen2-OAS application, kept as single prompt ["1"], the start character
- `num_prompts_sample`: int. Number of prompts to sample per step, by default set to 1.

Paramters to control GRPO modifications:

- `on_pol`: bool. True (default) to keep sampling from updating policy (2nd modification), False to sample from old policy as in default GRPO
- `training_scheme_default`: bool. False (default) to set weight synchronization every epoch rather than every step (1st modification)

Parameters to run bounded LD objective:

- `bound_thresh_ld`: int. Upper LD threshold bound 
- `RGT`: bool. Set to True to apply RGT reward

All other parameters described in `GermRL_train`

### Generation

To generate antibody sequences using a trained model:

```bash
python gen/generate.py \
    --base_path output/directory \
    --model_weights path/to/model/weights \
    --logger_file logs/generation.log \
    --temps 1.0 \
    --num_gen 1000 \
    --max_len 250 \
    --top_p_val 0.9
```

#### Generation Parameters

- `--base_path`: str. Output directory for generated sequences and analysis
- `--model_weights`: str. Path to trained model weights or "hugohrban/progen2-oas" for base model
- `--logger_file`: str. Path to log file
- `--temps`: float. Temperatures for generation (multiple allowed)
- `--num_gen`: int. Number of sequences to generate
- `--max_len`: int. Maximum sequence length
- `--top_p_val`: float. Top-p sampling parameter

### Output Files

Generation creates several output files in the specified base directory:

- `seq.csv`: Generated antibody sequences
- `LV_Fold.csv`: Sequences with LD and folding scores
- `v_calls.json`: V gene assignments
- `j_calls.json`: J gene assignments
- `seq_num_redo.json`: Regeneration statistics

## Project Structure

```
GermRL/
├── train/
│   ├── GermRL_train.py          # Main training script
│   ├── LD5_training.yaml        # Example training config
│   └── example_output_*/        # Training outputs
├── gen/
│   ├── generate.py              # Sequence generation script
│   └── policy_weights_LD5/      # Example trained weights
├── utils.py                     # Utility functions
├── ComputeLD.py                 # LD computation
├── testing_cpu.sh               # CPU testing script
└── testing.sh                   # GPU testing script
```

## Citation

If you use GermRL in your research, please cite:

```
[Your citation information here]
```

## License

[Your license information here]

## Contact

[Your contact information here]