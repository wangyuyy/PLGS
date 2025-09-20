iterations=30_000
gpu=$1
warmup=False
lod=0
ratio=1
update_init_factor=16
appearance_dim=0
port=35_005
scenes=('scannet/scene0050_02' 'scannet/scene0144_01' 'scannet/scene0221_01' 'scannet/scene0300_01' 'scannet/scene0354_00' 'scannet/scene0389_00'
        'scannet/scene0423_02' 'scannet/scene0427_00' 'scannet/scene0494_00' 'scannet/scene0616_00' 'scannet/scene0645_02' 'scannet/scene0693_00')
exp_name='plgs'
instance_exp_weight=(15_000 15_000 90_000 15_000 15_000 90_000 
                     15_000 15_000 15_000 15_000 15_000 15_000)
voxel_size=0.02
segment_conf_init=(0.8 0.8 0.95 0.8 0.8 0.95 
                   0.8 0.8 0.8 0.7 0.8 0.8)
segment_conf_final=(0.9 0.9 0.95 0.9 0.9 0.95 
                    0.9 0.9 0.9 0.8 0.9 0.9)
final_assignment_weight=(0.2 0.2 0.0125 0.2 0.2 0.2 
                         0.2 0.2 0.2 0.05 0.2 0.2)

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