#!/bin/bash

MODE=$1

case "$MODE" in
    news)
        POSE_PATH=/hpchome/baptiste26/data/RUV/news/SHuBERT/cropped_face
        MAIN_PATH=/hpchome/baptiste26/data/RUV/news/SHuBERT/face_dino
        FILE_LIST=/hpchome/baptiste26/data/RUV/news/SHuBERT/face_dino/face_features.list
        ;;
    L1)
        POSE_PATH=/hpchome/baptiste26/data/RUV/L1_signers/cropped_face
        MAIN_PATH=/hpchome/baptiste26/data/RUV/L1_signers/face_dino
        FILE_LIST=/hpchome/baptiste26/data/RUV/L1_signers/face_dino/face_features.list
        ;;
    ITM)
        POSE_PATH=/hpchome/baptiste26/data/signwiki/itm_shubert/cropped_face
        MAIN_PATH=/hpchome/baptiste26/data/signwiki/itm_shubert/face_dino
        FILE_LIST=/hpchome/baptiste26/data/signwiki/itm_shubert/face_dino/face_features.list
        ;;
    *)
        echo "Usage: $0 {news|L1|ITM}"
        exit 1
        ;;
esac

python ../write_list.py --input_dir $POSE_PATH \
    --output_path $MAIN_PATH \
    --output_file_name face_features \
    --ext .mp4 || exit 1

for i in {0..0}; do
    # adjust to the number of cpus/gpus you have. the goal is to download in parallel.
    cat >temp_slurm_script_$i.sh <<EOL
#!/bin/bash
#SBATCH --job-name=face_features_$i
#SBATCH --partition=gpu-2xA100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --output=/hpchome/baptiste26/my_code/SHuBERT/logs/slurm_face_features_%x.out
#SBATCH --error=/hpchome/baptiste26/my_code/SHuBERT/logs/slurm_face_features_%x.err
#SBATCH --time=03:00:00

source ~/.bashrc
conda activate dino

mkdir -p $MAIN_PATH

python dinov2_features.py --index "$i" \
                          --batch_size 5000 \
                          --files_list $FILE_LIST \
                          --output_folder $MAIN_PATH \
                          --dino_path /hpchome/baptiste26/models_weights/shubert_weights/face_dinov2_checkpoint.pth \
                          --time_limit 257890

EOL
    sbatch temp_slurm_script_$i.sh
    rm temp_slurm_script_$i.sh
done


