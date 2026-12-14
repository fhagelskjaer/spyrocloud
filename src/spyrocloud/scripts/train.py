import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import multiprocessing
import jsonargparse

import pytorch_lightning as pl
import pytorch_lightning.callbacks as cb
from pytorch_lightning.loggers.wandb import WandbLogger

from .. import dataloaders
from ..model import SpyroCloudModel, SpyroCloudModelConfig
from ..obj import SpyroCloudObjectConfig

def worker_init_fn(*_):
    # os.environ['OPENBLAS_NUM_THREADS'] = '1'
    # os.environ['MKL_NUM_THREADS'] = '1'
    # os.environ['OMP_NUM_THREADS'] = '1'
    pass

def main():
    # Parse command-line arguments
    parser = jsonargparse.ArgumentParser()
    parser.add_class_arguments(SpyroCloudObjectConfig, "obj")
    parser.add_class_arguments(SpyroCloudModelConfig, "model")
    # parser.add_class_arguments(SpyroCloudObjectConfig, "data_train")
    parser.add_class_arguments(
        pl.Trainer,
        "trainer",
        default=dict(
            max_steps=50_000,
            limit_val_batches=250,
            val_check_interval=5000,
            check_val_every_n_epoch=None,
        ),
        skip={"logger", "callbacks"},
        instantiate=False,
    )
    parser.add_argument('--mess', type=str, default='', help="Describe the training")
    parser.add_argument('--obj_idx', type=int, default=1, help="Object idx in the dataset.")
    parser.add_argument('--data_path', type=str, default="/workspace/bop/tless/train_pbr/", help="Path to training data.")
    parser.add_argument('--visib_fract', type=float, default=0.1, help="Visibility fraction for training/test data.")
    parser.add_argument('--backbone_load_path', type=str, default="", help="Path to load the object model.")
    parser.add_argument('--batch_size', type=int, default=1, help="Batch size for training.")
    parser.add_argument('--val_batch_size', type=int, default=1, help="Batch size for validation.")
    parser.add_argument('--dataset_index_range', type=str, default="1,20", help="The range for either test or train.")
    parser.add_argument('--use_normals', action='store_true', help="Whether to use normals in the point cloud data.")
    parser.add_argument('--num_workers', type=int, default=10, help="Number of workers for data loading.")
    parser.add_argument('--test_index', type=int, default=0, help="The bop scene for testing.")
    parser.add_argument("--wandb_project", type=str, default="spyrocloud", help="WandB project name for logging.")

    # for key in "model", "data_train", "data_valid":
    for key in ["model"]:
        parser.link_arguments("obj", f"{key}.obj", apply_on="instantiate")
    # parser.link_arguments("debug", "trainer.enable_checkpointing", lambda debug: not debug)

    args = parser.parse_args()
    cfg = parser.instantiate(args)

    # Assign parsed arguments to variables
    obj_idx = args.obj_idx
    data_path = args.data_path
    backbone_load_path = args.backbone_load_path
    batch_size = args.batch_size
    num_workers = args.num_workers
    visib_fract = args.visib_fract

    dataset_index_list=tuple(range(int(args.dataset_index_range.split(',')[0]),int(args.dataset_index_range.split(',')[1])))

    val_batch_size = args.val_batch_size

    # logging_filename = head_save_path.replace('.pth', '_training_log.txt')

    # logging.basicConfig(filename=logging_filename, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    # save the metadata of the training of the model
    # save_metadata(args, head_save_path, logging_filename)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")

    model = SpyroCloudModel(cfg.model, device)

    if not backbone_load_path == "":
        if model.cfg.vis_model == "keymatchnet":
            model.model_backbone.load_state_dict(torch.load(backbone_load_path, weights_only=True), strict=False)
            model.model_backbone = nn.DataParallel(model.model_backbone)
            model.model_backbone = model.model_backbone.module
        if model.cfg.vis_model in ["pointbert", "pointbertcolor", "pointllm"]:
            model.model_backbone.load_checkpoint(backbone_load_path)
    
    if data_path == "3D":
        datafolder = "create_dataset/3d_dataset/"
        training_models = [["0","create_dataset/box.ply"]]
        loader_valid = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, partition='test'),
                                                num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                            )

        loader_train = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, partition='train'),
                                                num_workers=num_workers, batch_size=batch_size, shuffle=True, drop_last=True,
                                                        )
    else:
        loader_train = DataLoader(dataloaders.Dataloader(idx=obj_idx, radius=model.cfg.obj.used_radius, num_of_points=model.cfg.n_points,
                                                    data_path=data_path, 
                                                    visib_fract=visib_fract,
                                                    normals_required=args.use_normals,
                                                    regular_grid=model.cfg.regular_grid,
                                                    center_transform=model.cfg.obj.frame.obj_t_frame,
                                                    rlast=model.cfg.r_last,
                                                    partition='train', dataset_index_list=dataset_index_list),
                                                    num_workers=num_workers, batch_size=batch_size, shuffle=True, drop_last=True,
                                                    worker_init_fn=worker_init_fn,
                                                    persistent_workers=True,
                                                    multiprocessing_context=multiprocessing.get_context("spawn")
                                                    )
        loader_valid = DataLoader(dataloaders.Dataloader(idx=obj_idx, radius=model.cfg.obj.used_radius, num_of_points=model.cfg.n_points,
                                                    data_path=data_path,
                                                    visib_fract=visib_fract,
                                                    normals_required=args.use_normals,
                                                    regular_grid=model.cfg.regular_grid,
                                                    center_transform=model.cfg.obj.frame.obj_t_frame,
                                                    rlast=model.cfg.r_last,
                                                    partition='val', dataset_index_list=[args.test_index]),
                                                    num_workers=num_workers, batch_size=val_batch_size, shuffle=False, drop_last=False,
                                                    worker_init_fn=worker_init_fn,
                                                    persistent_workers=True,
                                                    multiprocessing_context=multiprocessing.get_context("spawn")
                                                    )

    logger = WandbLogger(project=cfg.wandb_project, save_dir="./data")
    logger.log_hyperparams(args.as_flat())
    callbacks: list[pl.Callback] = [cb.LearningRateMonitor()]

    torch.set_float32_matmul_precision("high")
    trainer = pl.Trainer(
        **cfg.trainer,
        logger=logger,
        callbacks=callbacks,
    )
    trainer.fit(model=model, train_dataloaders=loader_train, val_dataloaders=loader_valid)

if __name__ == '__main__':
    main()
