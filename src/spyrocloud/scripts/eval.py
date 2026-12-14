import numpy as np

import multiprocessing
import jsonargparse

import torch
from torch.utils.data import DataLoader


from .. import dataloaders
from ..model import SpyroCloudModel


np.set_printoptions(suppress=True)

def worker_init_fn(*_):
    # os.environ['OPENBLAS_NUM_THREADS'] = '1'
    # os.environ['MKL_NUM_THREADS'] = '1'
    # os.environ['OMP_NUM_THREADS'] = '1'
    pass

def infer(
    spyro_path: str,
    data_path: str,
    obj_idx: int,
    device="cuda:0",
    top_k: int = 512,
    visib_fract: float = 0.1,
    test_index: str = "0,1",
    use_normals: bool = False,
):

    device = torch.device(device)

    test_dataset_index_list=tuple(range(int(test_index.split(',')[0]),int(test_index.split(',')[1])))

    batch_size = 1
    num_workers = 10

    model = SpyroCloudModel.load_eval_freeze(spyro_path, device, compile_model=True)

    if data_path == "3D":
        datafolder = "create_dataset/3d_dataset/"
        training_models = [["0","create_dataset/box.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    elif data_path == "wrs11":
        datafolder = "../wrs11/"
        training_models = [["0","data/21_MBRAC60-2-10.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    elif data_path == "novoz":
        datafolder = "../gpvn/novolog_obj1/"
        training_models = [["7","../novo_binpick/data/asply/216M002.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, center_transform=model.cfg.obj.frame.obj_t_frame, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    elif data_path == "novoa":
        datafolder = "../gpvn/novolog_obj2/"
        training_models = [["8","../novo_binpick/data/asply/216M003.ply"], ["17","../novo_binpick/data/asply/216M003.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, center_transform=model.cfg.obj.frame.obj_t_frame, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    else:
        test_loader = DataLoader(dataloaders.Dataloader(idx=obj_idx, radius=model.cfg.obj.used_radius, num_of_points=model.cfg.n_points,
                                                        data_path=data_path,
                                                        visib_fract=visib_fract,
                                                        center_transform=model.cfg.obj.frame.obj_t_frame,
                                                        normals_required=use_normals,
                                                        regular_grid=model.cfg.regular_grid,
                                                        rlast=model.cfg.r_last,
                                                        partition='val',
                                                        # partition='train',
                                                        dataset_index_list=test_dataset_index_list),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        worker_init_fn=worker_init_fn,
                                                        persistent_workers=True,
                                                        multiprocessing_context=multiprocessing.get_context("spawn")
                                                        )

    all_log_prob_gt = []

    

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            ll = model.eval_step(batch, top_k=top_k)
            all_log_prob_gt.append(ll)

    all_log_prob_gt = torch.cat(all_log_prob_gt).cpu().numpy()

    print(all_log_prob_gt.shape)
    print(all_log_prob_gt.mean(axis=0))


if __name__ == '__main__':
    jsonargparse.auto_cli(infer)
