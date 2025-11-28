# set up environment
import argparse
import datetime
import logging
import os
import random
import pandas as pd
from contextlib import nullcontext

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torchio as tio
from monai.losses import DiceCELoss, DiceLoss, DiceFocalLoss
from torch.backends import cudnn
from torch.cuda import amp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from segment_anything.build_sam3D import sam_model_registry3D
from utils.click_method import get_next_click3D_torch_2
from utils.data_loader import Dataset_Union_ALL, Union_Dataloader
from utils.data_paths import img_datas, val_datas
from utils.infer_utils import validate_paired_img_gt_smart_crop, validate_paired_img_gt
from losses import L1DFL

join = os.path.join

# %% set up parser
parser = argparse.ArgumentParser()
parser.add_argument('--task_name', type=str, default='union_train')
parser.add_argument('--click_type', type=str, default='random')
parser.add_argument('--multi_click', action='store_true', default=False)
parser.add_argument('--model_type', type=str, default='vit_b_ori')
parser.add_argument('--checkpoint', type=str, default='ckpt/sam_med3d.pth')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--work_dir', type=str, default='work_dir')

# train
parser.add_argument('--num_workers', type=int, default=24)
parser.add_argument('--gpu_ids', type=int, nargs='+', default=[0, 1])
parser.add_argument('--multi_gpu', action='store_true', default=False)
parser.add_argument('--resume', action='store_true', default=False)
parser.add_argument('--allow_partial_weight', action='store_true', default=False)

# lr_scheduler
parser.add_argument('--lr_scheduler', type=str, default='multisteplr')
parser.add_argument('--step_size', type=list, default=[120, 180])
parser.add_argument('--gamma', type=float, default=0.1)
parser.add_argument('--num_epochs', type=int, default=200)
parser.add_argument('--img_size', type=int, default=128)
parser.add_argument('--batch_size', type=int, default=12)
parser.add_argument('--accumulation_steps', type=int, default=20)
parser.add_argument('--lr', type=float, default=8e-4)
parser.add_argument('--weight_decay', type=float, default=0.1)
parser.add_argument('--port', type=int, default=12361)

args = parser.parse_args()

device = args.device
os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(i) for i in args.gpu_ids])
logger = logging.getLogger(__name__)
LOG_OUT_DIR = join(args.work_dir, args.task_name)
click_methods = {
    'random': get_next_click3D_torch_2,
}
MODEL_SAVE_PATH = join(args.work_dir, args.task_name)
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)


def build_model(args):
    sam_model = sam_model_registry3D[args.model_type](checkpoint=None).to(device)
    if args.multi_gpu:
        sam_model = DDP(sam_model, device_ids=[args.rank], output_device=args.rank)
    return sam_model


def get_dataloaders(args):
    train_dataset = Dataset_Union_ALL(
        paths=img_datas,
        transform=tio.Compose([
            tio.ToCanonical(),
            tio.CropOrPad(mask_name='label',
                          target_shape=(args.img_size, args.img_size,
                                        args.img_size)),  # crop only object region
            tio.RandomFlip(axes=(0, 1, 2)),
        ]),
        threshold=0)

    if args.multi_gpu:
        train_sampler = DistributedSampler(train_dataset)
        shuffle = False
    else:
        train_sampler = None
        shuffle = True

    # train_dataloader = tio.SubjectsLoader(
    train_dataloader = Union_Dataloader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_dataloader


# def validate_dataset(model, validation_data, num_clicks=1, crop_size=128, target_spacing=(1.5, 1.5, 1.5)):
#     """
#     Validate on a list of validation data pairs.
#     validation_data: List of dictionaries with 'CT', 'PT', 'GT' paths
#     """
#     model.eval()
#     dice_scores = []
    
#     with torch.no_grad():
        
#         if torch.distributed.get_rank() == 0:
#             for idx, data_item in enumerate(validation_data):
#                 try:
#                     img_path = data_item['image']  # or however you structure your paths
#                     gt_path = data_item['label']
#                     dice_score, category_scores =  validate_paired_img_gt_smart_crop(
#                                 model, img_path, gt_path,
#                                 min_crop_size=128,
#                                 max_crop_size=320,  # Adjust based on your GPU memory
#                                 num_clicks=1
#                             )
#                     dice_scores.append(dice_score)
                    
#                     if idx % 10 == 0:  # Print progress every 10 samples
#                         print(f"Validation progress: {idx+1}/{len(validation_data)}, Current Dice: {dice_score:.4f}")
                        
#                 except Exception as e:
#                     print(f"Error validating sample {idx}: {e}")
#                     dice_scores.append(0.0)  # Add 0 for failed samples

#     model.train()  # Switch back to training mode
#     return np.mean(dice_scores) if dice_scores else 0.0

@torch.inference_mode()
def validate_dataset(model, validation_data, num_clicks=1, crop_size=128, target_spacing=(1.5, 1.5, 1.5)):
    was_training = model.training
    model.eval()

    dist_active = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if dist_active else 1
    rank = dist.get_rank() if dist_active else 0

    # (optional but recommended) sync before starting validation
    if dist_active:
        dist.barrier()

    # Shard roughly evenly to balance time
    if world_size > 1:
        import numpy as np
        shards = np.array_split(np.arange(len(validation_data)), world_size)
        idxs = shards[rank]
        shard = [validation_data[i] for i in idxs]
    else:
        shard = validation_data

    run_model = model.module if hasattr(model, "module") else model
    local_scores = []

    for idx, data_item in enumerate(shard):
        try:
            img_path = data_item['image']; gt_path = data_item['label']
            dice_score, _ = validate_paired_img_gt_smart_crop(
                run_model, img_path, gt_path,
                min_crop_size=128, max_crop_size=320,
                num_clicks=num_clicks, target_spacing=target_spacing
            )
            # dice_score, _ = validate_paired_img_gt(
            #     run_model, img_path, gt_path, 
            #     output_path = None, num_clicks=1, crop_size=128, 
            #     target_spacing=(1.5, 1.5, 1.5), seed=233)
            
            local_scores.append(float(dice_score))
            if rank == 0 and idx % 10 == 0:
                print(f"[Val] Progress shard {idx+1}/{len(shard)} | Dice: {dice_score:.4f}")
        except Exception as e:
            print(f"[Rank {rank}] Validation error on item {idx}: {e}")
            local_scores.append(0.0)

    # Robust global mean: sum+count
    device = next(run_model.parameters()).device
    local_sum = torch.tensor([sum(local_scores)], device=device, dtype=torch.float32)
    local_cnt = torch.tensor([len(local_scores)], device=device, dtype=torch.float32)

    if dist_active:
        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_cnt, op=dist.ReduceOp.SUM)

    global_sum = local_sum.item()
    global_cnt = int(local_cnt.item())
    mean_dice = (global_sum / global_cnt) if global_cnt > 0 else 0.0

    # (optional) sync after validation to keep epochs aligned
    if dist_active:
        dist.barrier()

    if was_training:
        model.train()

    return float(mean_dice)


class BaseTrainer:

    def __init__(self, model, dataloaders, args):

        self.model = model
        self.dataloaders = dataloaders
        self.args = args
        self.best_loss = np.inf
        self.best_dice = 0.0
        self.step_best_loss = np.inf
        self.step_best_dice = 0.0
        self.losses = []
        self.dices = []
        self.ious = []
        self.set_loss_fn()
        self.set_optimizer()
        self.set_lr_scheduler()
        self.set_validation_data(val_datas=val_datas)
        if (args.resume):
            self.init_checkpoint(
                join(self.args.work_dir, self.args.task_name, 'sam_model_latest.pth'))
        else:
            self.init_checkpoint(self.args.checkpoint)

        self.norm_transform = tio.ZNormalization(masking_method=lambda x: x > 0)
        
    def set_validation_data(self, val_datas):
        """Add this method to BaseTrainer.__init__ or call it after initialization"""
        self.validation_data = val_datas
        self.val_dices = []
        self.best_val_dice = 0.0

    def set_loss_fn(self):
        self.seg_loss = DiceCELoss(sigmoid=True, squared_pred=True, reduction='mean')
        # self.seg_loss = DiceLoss(sigmoid=True, reduction='mean')
        # self.seg_loss = DiceFocalLoss(sigmoid=True, reduction='mean')
        # self.seg_loss = L1DFL()

    def set_optimizer(self):
        if self.args.multi_gpu:
            sam_model = self.model.module
        else:
            sam_model = self.model

        self.optimizer = torch.optim.AdamW(
            [
                {
                    'params': sam_model.image_encoder.parameters()
                },  # , 'lr': self.args.lr * 0.1},
                {
                    'params': sam_model.prompt_encoder.parameters(),
                    'lr': self.args.lr * 0.1
                },
                {
                    'params': sam_model.mask_decoder.parameters(),
                    'lr': self.args.lr * 0.1
                },
            ],
            lr=self.args.lr,
            betas=(0.9, 0.999),
            weight_decay=self.args.weight_decay)

    def set_lr_scheduler(self):
        if self.args.lr_scheduler == "multisteplr":
            self.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer,
                                                                     self.args.step_size,
                                                                     self.args.gamma)
        elif self.args.lr_scheduler == "steplr":
            self.lr_scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer,
                                                                self.args.step_size[0],
                                                                self.args.gamma)
        elif self.args.lr_scheduler == 'coswarm':
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer)
        else:
            self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer, 0.1)

    def init_checkpoint(self, ckp_path):
        last_ckpt = None
        if os.path.exists(ckp_path):
            if self.args.multi_gpu:
                dist.barrier()
                last_ckpt = torch.load(ckp_path, map_location=self.args.device, weights_only=False)
            else:
                last_ckpt = torch.load(ckp_path, map_location=self.args.device, weights_only=False)

        if last_ckpt:
            if (self.args.allow_partial_weight):
                if self.args.multi_gpu:
                    self.model.module.load_state_dict(last_ckpt['model_state_dict'], strict=False)
                else:
                    self.model.load_state_dict(last_ckpt['model_state_dict'], strict=False)
            else:
                if self.args.multi_gpu:
                    self.model.module.load_state_dict(last_ckpt['model_state_dict'])
                else:
                    self.model.load_state_dict(last_ckpt['model_state_dict'])
            if not self.args.resume:
                self.start_epoch = 0
            else:
                self.start_epoch = last_ckpt['epoch']
                self.optimizer.load_state_dict(last_ckpt['optimizer_state_dict'])
                self.lr_scheduler.load_state_dict(last_ckpt['lr_scheduler_state_dict'])
                self.losses = last_ckpt['losses']
                self.dices = last_ckpt['dices']
                self.best_loss = last_ckpt['best_loss']
                self.best_dice = last_ckpt['best_dice']
            print(f"Loaded checkpoint from {ckp_path} (epoch {self.start_epoch})")
        else:
            self.start_epoch = 0
            print(f"No checkpoint found at {ckp_path}, start training from scratch")

    def save_checkpoint(self, epoch, state_dict, describe="last"):
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": state_dict,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
                "losses": self.losses,
                "dices": self.dices,
                "best_loss": self.best_loss,
                "best_dice": self.best_dice,
                "args": self.args,
                # "used_datas": img_datas,
            }, join(MODEL_SAVE_PATH, f"sam_model_{describe}.pth"))

    def batch_forward(self, sam_model, image_embedding, gt3D, low_res_masks, points=None):

        sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
            points=points,
            boxes=None,
            masks=low_res_masks,
        )
        low_res_masks, iou_predictions = sam_model.mask_decoder(
            image_embeddings=image_embedding.to(device),  # (B, 256, 64, 64)
            image_pe=sam_model.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
            multimask_output=False,
        )
        prev_masks = F.interpolate(low_res_masks,
                                   size=gt3D.shape[-3:],
                                   mode='trilinear',
                                   align_corners=False)
        return low_res_masks, prev_masks

    def get_points(self, prev_masks, gt3D):
        batch_points, batch_labels = click_methods[self.args.click_type](prev_masks, gt3D)

        points_co = torch.cat(batch_points, dim=0).to(device)
        points_la = torch.cat(batch_labels, dim=0).to(device)

        self.click_points.append(points_co)
        self.click_labels.append(points_la)

        points_multi = torch.cat(self.click_points, dim=1).to(device)
        labels_multi = torch.cat(self.click_labels, dim=1).to(device)

        if self.args.multi_click:
            points_input = points_multi
            labels_input = labels_multi
        else:
            points_input = points_co
            labels_input = points_la
        return points_input, labels_input

    def interaction(self, sam_model, image_embedding, gt3D, num_clicks):
        return_loss = 0
        prev_masks = torch.zeros_like(gt3D).to(gt3D.device)
        low_res_masks = F.interpolate(prev_masks.float(),
                                      size=(args.img_size // 4, args.img_size // 4,
                                            args.img_size // 4))
        random_insert = np.random.randint(2, 9)
        for num_click in range(num_clicks):
            points_input, labels_input = self.get_points(prev_masks, gt3D)

            if num_click == random_insert or num_click == num_clicks - 1:
                low_res_masks, prev_masks = self.batch_forward(sam_model,
                                                               image_embedding,
                                                               gt3D,
                                                               low_res_masks,
                                                               points=None)
            else:
                low_res_masks, prev_masks = self.batch_forward(sam_model,
                                                               image_embedding,
                                                               gt3D,
                                                               low_res_masks,
                                                               points=[points_input, labels_input])
            loss = self.seg_loss(prev_masks, gt3D)
            return_loss += loss
        return prev_masks, return_loss
    
    # def validate_epoch(self, epoch):
    #     """Add this method to BaseTrainer"""
    #     if not hasattr(self, 'validation_data') or not self.validation_data:
    #         return 0.0
        
    #     print(f"Running validation for epoch {epoch}")
        
    #     if self.args.multi_gpu:
    #         sam_model = self.model.module
    #     else:
    #         sam_model = self.model
        
    #     val_dice = validate_dataset(
    #         sam_model, 
    #         self.validation_data, 
    #         num_clicks=1,  # You can adjust this
    #         crop_size=self.args.img_size,
    #         target_spacing=(1.5, 1.5, 1.5)
    #     )
        
    #     return val_dice
    
    def validate_epoch(self, epoch):
        if not hasattr(self, 'validation_data') or not self.validation_data:
            return 0.0

        # if dist.is_available() and dist.is_initialized():
        #     dist.barrier()  # all ranks arrive together

        if not self.args.multi_gpu or self.args.rank == 0:
            print(f"Running validation for epoch {epoch}")

        sam_model = self.model.module if self.args.multi_gpu else self.model
        val_dice = validate_dataset(
            sam_model, self.validation_data,
            num_clicks=1, crop_size=self.args.img_size, target_spacing=(1.5, 1.5, 1.5)
        )

        # if dist.is_available() and dist.is_initialized():
        #     dist.barrier()  # all ranks leave together

        return val_dice

    
    def save_validation_checkpoint(self, epoch, state_dict, val_dice):
        """Add this method to BaseTrainer"""
        if val_dice > self.best_val_dice:
            self.best_val_dice = val_dice
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": state_dict,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
                "losses": self.losses,
                "dices": self.dices,
                "val_dices": self.val_dices,
                "best_loss": self.best_loss,
                "best_dice": self.best_dice,
                "best_val_dice": self.best_val_dice,
                "args": self.args,
            }, join(MODEL_SAVE_PATH, f"sam_model_val_dice_best.pth"))
            print(f"New best validation dice: {val_dice:.4f}")
    
    def plot_validation_result(self):
        """Add this method to BaseTrainer"""
        if hasattr(self, 'val_dices') and self.val_dices:
            plt.figure(figsize=(10, 5))
            
            plt.subplot(1, 2, 1)
            plt.plot(self.dices, label='Train Dice')
            plt.plot(self.val_dices, label='Val Dice')
            plt.title('Dice Score Comparison')
            plt.xlabel('Epoch')
            plt.ylabel('Dice')
            plt.legend()
            
            plt.subplot(1, 2, 2)
            plt.plot(self.losses, label='Train Loss')
            plt.title('Training Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(join(MODEL_SAVE_PATH, 'train_val_curves.png'))
            plt.close()


    def get_dice_score(self, prev_masks, gt3D):

        def compute_dice(mask_pred, mask_gt):
            mask_threshold = 0.5

            mask_pred = (mask_pred > mask_threshold)
            mask_gt = (mask_gt > 0)

            volume_sum = mask_gt.sum() + mask_pred.sum()
            if volume_sum == 0:
                return np.NaN
            volume_intersect = (mask_gt & mask_pred).sum()
            return 2 * volume_intersect / volume_sum

        pred_masks = (prev_masks > 0.5)
        true_masks = (gt3D > 0)
        dice_list = []
        for i in range(true_masks.shape[0]):
            dice_list.append(compute_dice(pred_masks[i], true_masks[i]))
        return (sum(dice_list) / len(dice_list)).item()

    def train_epoch(self, epoch, num_clicks):
        epoch_loss = 0
        epoch_iou = 0
        self.model.train()
        if self.args.multi_gpu:
            sam_model = self.model.module
        else:
            sam_model = self.model
            self.args.rank = -1

        if not self.args.multi_gpu or (self.args.multi_gpu and self.args.rank == 0):
            tbar = tqdm(self.dataloaders)
        else:
            tbar = self.dataloaders

        self.optimizer.zero_grad()
        step_loss = 0
        epoch_dice = 0
        for step, data3D in enumerate(tbar):
            try:
                image3D, gt3D = data3D["image"], data3D["label"]
            except Exception as e:
                print(f"Error processing batch at step {step}: {e}")
            # import pdb; pdb.set_trace()
            my_context = self.model.no_sync if self.args.rank != - \
                1 and step % self.args.accumulation_steps != 0 else nullcontext

            with my_context():

                image3D = self.norm_transform(image3D.squeeze(dim=1))  # (N, C, W, H, D)
                image3D = image3D.unsqueeze(dim=1)

                image3D = image3D.to(device)
                gt3D = gt3D.to(device).float()#type(torch.long)
                with torch.amp.autocast("cuda"):
                    image_embedding = sam_model.image_encoder(image3D)

                    self.click_points = []
                    self.click_labels = []

                    pred_list = []

                    prev_masks, loss = self.interaction(sam_model,
                                                        image_embedding,
                                                        gt3D,
                                                        num_clicks=11)

                epoch_loss += loss.item()
                epoch_dice += self.get_dice_score(prev_masks, gt3D)
                cur_loss = loss.item()

                loss /= self.args.accumulation_steps

                self.scaler.scale(loss).backward()

            if step % self.args.accumulation_steps == 0 and step != 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                print_loss = step_loss / self.args.accumulation_steps
                step_loss = 0
                print_dice = self.get_dice_score(prev_masks, gt3D)
            else:
                step_loss += cur_loss

            if not self.args.multi_gpu or (self.args.multi_gpu and self.args.rank == 0):
                if step % self.args.accumulation_steps == 0 and step != 0:
                    print(f'Epoch: {epoch}, Step: {step}, Loss: {print_loss}, Dice: {print_dice}')
                    if print_dice > self.step_best_dice:
                        self.step_best_dice = print_dice
                        if print_dice > 0.9:
                            self.save_checkpoint(epoch,
                                                 sam_model.state_dict(),
                                                 describe=f'{epoch}_step_dice:{print_dice}_best')
                    if print_loss < self.step_best_loss:
                        self.step_best_loss = print_loss

        epoch_loss /= step + 1
        epoch_dice /= step + 1

        return epoch_loss, epoch_iou, epoch_dice, pred_list

    def eval_epoch(self, epoch, num_clicks):
        return 0

    def plot_result(self, plot_data, description, save_name):
        plt.plot(plot_data)
        plt.title(description)
        plt.xlabel('Epoch')
        plt.ylabel(f'{save_name}')
        plt.savefig(join(MODEL_SAVE_PATH, f'{save_name}.png'))
        plt.close()

    def train(self):
        """
        Replace the existing train method in BaseTrainer with this one.
        Only adds validation calls - everything else stays the same.
        """
        self.scaler = torch.amp.GradScaler("cuda")
        
        # Validation frequency (validate every N epochs)
        val_interval = 2  # Adjust this as needed
        csv_path = join(MODEL_SAVE_PATH, 'train_results.csv')
        
        for epoch in range(self.start_epoch, self.args.num_epochs):
            if not self.args.multi_gpu or self.args.rank == 0:
                print(f'Epoch: {epoch}/{self.args.num_epochs}')

            if self.args.multi_gpu:
                dist.barrier()
                self.dataloaders.sampler.set_epoch(epoch)

            num_clicks = np.random.randint(1, 21)
            epoch_loss, epoch_iou, epoch_dice, pred_list = self.train_epoch(epoch, num_clicks)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            if self.args.multi_gpu:
                dist.barrier()

            # Compute state_dict for everyone (but only rank0 will use it)
            if self.args.multi_gpu:
                state_dict = self.model.module.state_dict()
            else:
                state_dict = self.model.state_dict()

            if not self.args.multi_gpu or self.args.rank == 0:
                self.losses.append(epoch_loss)
                self.dices.append(epoch_dice)
                print(f'EPOCH: {epoch}, Loss: {epoch_loss}')
                print(f'EPOCH: {epoch}, Dice: {epoch_dice}')
                logger.info(f'Epoch\t {epoch}\t : loss: {epoch_loss}, dice: {epoch_dice}')

                # save latest + best checkpoints
                self.save_checkpoint(epoch, state_dict, describe='latest')
                if epoch_loss < self.best_loss:
                    self.best_loss = epoch_loss
                    self.save_checkpoint(epoch, state_dict, describe='loss_best')
                if epoch_dice > self.best_dice:
                    self.best_dice = epoch_dice
                    self.save_checkpoint(epoch, state_dict, describe='dice_best')

                # save train results to CSV
                row = pd.DataFrame([{'epoch': epoch, 'dice': epoch_dice, 'loss': epoch_loss}])
                if os.path.exists(csv_path):
                    row.to_csv(csv_path, mode='a', header=False, index=False)
                else:
                    row.to_csv(csv_path, index=False)

            # ===== VALIDATION =====
            if (epoch + 1) % val_interval == 0 or epoch == self.args.num_epochs - 1:
                # if self.args.multi_gpu:
                #     dist.barrier()
                val_dice = self.validate_epoch(epoch)
                # if self.args.multi_gpu:
                #     dist.barrier()

                if not self.args.multi_gpu or self.args.rank == 0:
                    if hasattr(self, 'val_dices'):
                        self.val_dices.append(val_dice)
                        print(f'EPOCH: {epoch}, Validation Dice: {val_dice}')
                        logger.info(f'Epoch\t {epoch}\t : val_dice: {val_dice}')

                        self.save_validation_checkpoint(epoch, state_dict, val_dice)

                        val_df = pd.DataFrame({
                            'epoch': range(len(self.val_dices)),
                            'val_dice': self.val_dices
                        })
                        val_df.to_csv(join(MODEL_SAVE_PATH, 'validation_results.csv'), index=False)

                # ===== END VALIDATION ADDITION =====

                    # Update plotting to include validation
                    if hasattr(self, 'val_dices') and self.val_dices:
                        self.plot_validation_result()
                    else:
                        self.plot_result(self.losses, 'Dice + Cross Entropy Loss', 'Loss')
                        self.plot_result(self.dices, 'Dice', 'Dice')
                    
        logger.info('=====================================================================')
        logger.info(f'Best loss: {self.best_loss}')
        logger.info(f'Best dice: {self.best_dice}')
        if hasattr(self, 'best_val_dice'):
            logger.info(f'Best val dice: {self.best_val_dice}')
        logger.info(f'Total loss: {self.losses}')
        logger.info(f'Total dice: {self.dices}')
        if hasattr(self, 'val_dices'):
            logger.info(f'Total val dice: {self.val_dices}')
        logger.info('=====================================================================')
        logger.info(f'args : {self.args}')
        logger.info('=====================================================================')


def init_seeds(seed=0, cuda_deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Speed-reproducibility tradeoff https://pytorch.org/docs/stable/notes/randomness.html
    if cuda_deterministic:  # slower, more reproducible
        cudnn.deterministic = True
        cudnn.benchmark = False
    else:  # faster, less reproducible
        cudnn.deterministic = False
        cudnn.benchmark = True


def device_config(args):
    try:
        if not args.multi_gpu:
            # Single GPU
            if args.device == 'mps':
                args.device = torch.device('mps')
            else:
                args.device = torch.device(f"cuda:{args.gpu_ids[0]}")
        else:
            args.nodes = 1
            args.ngpus_per_node = len(args.gpu_ids)
            args.world_size = args.nodes * args.ngpus_per_node

    except RuntimeError as e:
        print(e)


def main():
    mp.set_sharing_strategy('file_system')
    device_config(args)
    if args.multi_gpu:
        mp.spawn(main_worker, nprocs=args.world_size, args=(args, ))
    else:
        random.seed(2023)
        np.random.seed(2023)
        torch.manual_seed(2023)
        # Load datasets
        dataloaders = get_dataloaders(args)
        # Build model
        model = build_model(args)
        # Create trainer
        trainer = BaseTrainer(model, dataloaders, args)

        # Train
        trainer.train()


def main_worker(rank, args):
    setup(rank, args.world_size)

    torch.cuda.set_device(rank)
    args.num_workers = int(args.num_workers / args.ngpus_per_node)
    args.device = torch.device(f"cuda:{rank}")
    args.rank = rank

    init_seeds(2023 + rank)

    cur_time = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    logging.basicConfig(format='[%(asctime)s] - %(message)s',
                        datefmt='%Y/%m/%d %H:%M:%S',
                        level=logging.INFO if rank in [-1, 0] else logging.WARN,
                        filemode='w',
                        filename=os.path.join(LOG_OUT_DIR, f'output_{cur_time}.log'))

    dataloaders = get_dataloaders(args)
    model = build_model(args)
    trainer = BaseTrainer(model, dataloaders, args)
    trainer.train()
    cleanup()


def setup(rank, world_size):
    # initialize the process group
    dist.init_process_group(backend='nccl',
                            init_method=f'tcp://127.0.0.1:{args.port}',
                            world_size=world_size,
                            rank=rank)


def cleanup():
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
