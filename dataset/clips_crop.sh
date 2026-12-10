#!/bin/bash

MODE=$1

case "$MODE" in
    news)
        INPUT_DIR=/hpchome/baptiste26/data/RUV/news/ruv_original
        MAIN_PATH=/hpchome/baptiste26/data/RUV/news/SHuBERT/cropped
        EXT=mp4
        N_JOBS=60
        BATCH_SIZE=2
        ;;
    L1)
        INPUT_DIR=/hpchome/baptiste26/data/RUV/L1_signers/original
        MAIN_PATH=/hpchome/baptiste26/data/RUV/L1_signers/cropped
        EXT=mp4
        N_JOBS=50
        BATCH_SIZE=8
        ;;
    *)
        echo "Usage: $0 {news|L1}"
        exit 1
        ;;
esac

python ../write_list.py --input_dir $INPUT_DIR \
    --output_path $MAIN_PATH \
    --output_file_name clips_bbox \
    --ext $EXT || exit 1

for i in $(seq 0 $((N_JOBS - 1))); do
    cat >temp_slurm_script_$i.sh <<EOL
#!/bin/bash
#SBATCH --job-name=crop_${MODE}_$i
#SBATCH --partition=64cpu_256mem
#SBATCH --cpus-per-task=24
#SBATCH --output=/hpchome/baptiste26/my_code/SHuBERT/logs/slurm_crops_%x.out
#SBATCH --error=/hpchome/baptiste26/my_code/SHuBERT/logs/slurm_crops_%x.err

source ~/.bashrc
conda activate feature_extraction

mkdir -p $MAIN_PATH
touch $MAIN_PATH/problem.txt

for k in \$(seq 0 $((BATCH_SIZE - 1))); do
  python clips_bbox.py --index \$(($BATCH_SIZE*$i + k)) \\
                        --batch_size 1 \\
                        --files_list $MAIN_PATH/clips_bbox.list \\
                        --output_clips_directory $MAIN_PATH \\
                        --problem_file_path $MAIN_PATH/problem.txt \\
                        --yolo_model_path /hpchome/baptiste26/models_weights/yolov8n.pt &
done
wait
EOL
    sbatch temp_slurm_script_$i.sh
    rm temp_slurm_script_$i.sh
done