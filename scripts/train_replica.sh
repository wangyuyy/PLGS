iterations=30_000
gpu=$1
warmup=False
lod=0
ratio=1
update_init_factor=16
appearance_dim=0
port=35_000
scenes=('replica/room_0' 'replica/room_1' 'replica/room_2' 'replica/office_0' 'replica/office_2' 'replica/office_3' 'replica/office_4')
exp_name='plgs'
instance_exp_weight=(15_000 15_000 15_000 15_000 15_000 30_000 15_000)
voxel_size=0.002
segment_conf_init=(0.65 0.65 0.65 0.65 0.75 0.65 0.65)
segment_conf_final=(0.85 0.85 0.85 0.85 0.85 0.85 0.85)
final_assignment_weight=(0.2 0.2 0.15 0.2 0.2 0.05 0.2)

len=${#scenes[@]}
time=$(date "+%Y-%m-%d_%H:%M:%S")

for ((i=0; i<len; i++)); do
    CUDA_VISIBLE_DEVICES=${gpu} python train.py \
        --eval -s data/${scenes[$i]} \
        -m outputs/${scenes[$i]}/${exp_name}/${time} \
        --lod ${lod} \
        --final_assignment_weight ${final_assignment_weight[$i]} \
        --instance_exp_weight ${instance_exp_weight[$i]} \
        --voxel_size ${voxel_size} \
        --segment_conf_init ${segment_conf_init[$[i]]} \
        --segment_conf_final ${segment_conf_final[$[i]]} \
        --update_init_factor ${update_init_factor} \
        --ratio ${ratio} \
        --appearance_dim ${appearance_dim} \
        --iterations ${iterations} \
        --port ${port} 
done