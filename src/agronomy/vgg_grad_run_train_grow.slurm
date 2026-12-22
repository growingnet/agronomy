#!/bin/bash

#SBATCH --output=/home/tau/%u/tau_frugal/%u/logs/slurm-%x-%j.out
#SBATCH --error=/home/tau/%u/tau_frugal/%u/logs/slurm-%x-%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=6
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --partition=tau
#SBATCH --exclude=margpu0[18,20,21,24-27,29]

nvidia-smi

uv run python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

# Create logs directory if it doesn't exist
COMMAND="mkdir -p /home/tau/${USER}/tau_frugal/${USER}/logs"
echo ${COMMAND}
eval ${COMMAND}

# Get git commit and check for uncommitted changes in current workdir
echo "=== Current workdir git status ==="
git log -1 --oneline
git status --short

# Get git commit and check for uncommitted changes in gromo module
GROMO_PATH=$(uv run python -c "import gromo; import os; print(os.path.dirname(os.path.dirname(os.path.dirname(gromo.__file__))))" 2>/dev/null)
if [ -n "$GROMO_PATH" ] && [ -d "$GROMO_PATH/.git" ]; then
    echo ""
    echo "=== gromo module git status (at $GROMO_PATH) ==="
    git -C "$GROMO_PATH" log -1 --oneline
    git -C "$GROMO_PATH" status --short
fi

echo ""
echo "Starting job ${SLURM_JOB_ID} on hostname: $(hostname) / SLURMD_NODENAME: ${SLURMD_NODENAME} at $(date)"

T=dataset_config.transforms
PAPER=(dataset_config=cifar10 +model.downsampling=stride +model.use_bias=false optimizer.weight_decay=0
  $T.augmented.transforms.0.padding=2 $T.augmented.transforms.0.padding_mode=constant
  "$T.augmented.transforms.3.mean=[0,0,0]" "$T.augmented.transforms.3.std=[1,1,1]"
  "$T.standard.transforms.1.mean=[0,0,0]" "$T.standard.transforms.1.std=[1,1,1]")
FIXED=(growing=none schedule.growth_steps_per_layer=0 schedule.growth_warmup_steps=0
  schedule.training_steps_after_growth=200 lr_scheduler.scheduler_object.T_max=200 model.reduction_factor=1.0)

# GradMax, still starting from 2.37M with 3 growing layers
COMMAND="uv run agronomy --config-name=gradmax_vgg -m "${PAPER[@]}" schedule.growth_warmup_steps=19 lr_scheduler.scheduler_object.T_max=207 tracker.experiment_name=vgg-paper-gradmax dataset_config=cifar10,cifar100 general.seed=0,1,2"


echo ${COMMAND}
eval ${COMMAND}
