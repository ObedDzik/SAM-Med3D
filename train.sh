# python train.py \
#  --batch_size 2 \
#  --num_workers 4 \
#  --task_name "ft_b2x1" \
#  --checkpoint "ckpt/sam_med3d_turbo.pth" \
#  --lr 8e-5

 python train.py \
 --batch_size 2 \
 --num_workers 4 \
 --task_name "sammed_pet_seg" \
 --checkpoint "/data/blobfuse/PSMA_PCA_LESIONS_SEGMENTATION/sam_med3d_turbo.pth" \
 --lr 8e-5 \
 --workdir "/data/blobfuse/PSMA_PCA_LESIONS_SEGMENTATION"

 