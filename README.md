# SpyroCloud

This is the repository for SpyroCloud a point cloud based version of SpyroPose.

Paper available at [arxiv](https://arxiv.org/pdf/2612.21799) and was presented at ICRAI 2026.

## Installation

    uv sync spyrocloud

For training download the PointBERT pretrained model from [here](https://huggingface.co/ULIP/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained) and place it in the `data` folder.

    wget https://huggingface.co/datasets/SFXX/ulip/resolve/main/ULIP-2/pretrained_models/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt -P data/

To download the BOP datasets, please follow the instructions [here](https://bop.felk.cvut.cz/datasets/) and place the datasets in the `spyropose/data/bop` folder.

## Train Model

    uv run -m spyrocloud.scripts.train  --obj_idx 10 --data_path ../spyropose/data/bop/itodd/train_pbr/ --obj.obj ../spyropose/data/bop/itodd/models/obj_000010.ply --backbone_load_path data/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt --batch_size 8 --dataset_index_range "0,49" --test_index 49 --model.regular_grid False

## Current Model to Run

    uv run -m spyrocloud.scripts.infer data/spyrocloud/scewqdtd/ data/bop/itodd/test/ 10 data/bop/itodd/models/obj_000010.ply --test_index="1,2" --test_score=True

To speed up inference, pass `--amp=True` to run the vision backbone and MLP heads in bf16 autocast, and/or `--compile_model=True` to `torch.compile` the vision backbone (the first scene will be slower due to one-time compilation):

    uv run -m spyrocloud.scripts.infer data/spyrocloud/scewqdtd/ data/bop/itodd/test/ 10 data/bop/itodd/models/obj_000010.ply --test_index="1,2" --test_score=True --amp=True --compile_model=True

