#!/bin/bash
#SBATCH --job-name=adapting_shubert
#SBATCH --partition=gpu-1xA100
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --time=10:00:00
#SBATCH --output=/hpchome/baptiste26/my_code/SHuBERT/logs/adapting_shubert_%j.out
#SBATCH --error=/hpchome/baptiste26/my_code/SHuBERT/logs/adapting_shubert_%j.err

source ~/.bashrc
conda activate shubert_train_env

CONFIG=$1
RUN_DIR=$2

ulimit -n 65535
export NCCL_TIMEOUT=1200
export WORLD_SIZE=${SLURM_NTASKS:-1}

REPO=/hpchome/baptiste26/my_code/SHuBERT
CONFIG_DIR=$REPO/fairseq/examples/shubert/config
CONFIG_NAME=$CONFIG
LOG_DIR=$REPO/$RUN_DIR

mkdir -p $LOG_DIR
cd $REPO/fairseq

PYTHONPATH=$PYTHONPATH:$REPO/fairseq:$REPO/fairseq/examples \
    srun fairseq-hydra-train \
    --config-dir $CONFIG_DIR \
    --config-name $CONFIG_NAME \
    common.user_dir=$REPO/fairseq/examples/shubert \
    checkpoint.save_dir=$LOG_DIR/ckpt \
    common.log_file=$LOG_DIR/log.txt \
    common.tensorboard_logdir=$LOG_DIR/tb \
    distributed_training.distributed_world_size=$WORLD_SIZE