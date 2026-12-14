from easydict import EasyDict
import yaml
from .bertfiles.point_encoder import PointTransformer
import torch.nn as nn

def merge_new_config(config, new_config):
    for key, val in new_config.items():
        if not isinstance(val, dict):
            if key == '_base_':
                with open(new_config['_base_'], 'r') as f:
                    try:
                        val = yaml.load(f, Loader=yaml.FullLoader)
                    except:
                        val = yaml.load(f)
                config[key] = EasyDict()
                merge_new_config(config[key], val)
            else:
                config[key] = val
                continue
        if key not in config:
            config[key] = EasyDict()
        merge_new_config(config[key], val)
    return config

def cfg_from_yaml_file(cfg_file):
    config = EasyDict()
    with open(cfg_file, 'r') as f:
        new_config = yaml.load(f, Loader=yaml.FullLoader)
    merge_new_config(config=config, new_config=new_config)
    return config

class LoadPointLLMFromBert:
    
    def __init__(self, point_bert_config_addr, use_color=True):

        print(f"Loading PointBERT config from {point_bert_config_addr}.")
        point_bert_config = cfg_from_yaml_file(point_bert_config_addr)
        # if getattr(config, "use_color", False):
        if use_color:
            point_bert_config.model.point_dims = 6
        use_max_pool = getattr(point_bert_config.model, "use_max_pool", False) # * default is false
        
        self.point_backbone = PointTransformer(point_bert_config.model, use_max_pool=use_max_pool)
        # logger.info(f"Using {self.point_backbone.point_dims} dim of points.")

        self.point_backbone_config = {
            "point_cloud_dim": point_bert_config.model.point_dims,
            "backbone_output_dim": point_bert_config.model.trans_dim if not use_max_pool else point_bert_config.model.trans_dim * 2,
            "project_output_dim": 4096, # TODO self.config.hidden_size,
            "point_token_len": point_bert_config.model.num_group + 1 if not use_max_pool else 1, # * number of output features, with cls token
            "mm_use_point_start_end": True, # TODO self.config.mm_use_point_start_end,
            "projection_hidden_layer": point_bert_config.model.get('projection_hidden_layer', 0),
            "use_max_pool": use_max_pool
        }
        if point_bert_config.model.get('projection_hidden_layer', 0) > 0:
            self.point_backbone_config["projection_hidden_dim"] = point_bert_config.model.projection_hidden_dim # a list
        
        # logger.info(f"Use max pool is {use_max_pool}. Number of point token is {self.point_backbone_config['point_token_len']}.")

        # * print relevant info with projection layers
        backbone_output_dim = self.point_backbone_config["backbone_output_dim"]
        # logger.info(f"Point backbone output dim: {backbone_output_dim}.")
        # logger.info(f"Use {self.point_backbone_config['projection_hidden_layer']} projection hiddent layers.")
        if self.point_backbone_config['projection_hidden_layer'] > 0:
            # Add projection layer with linear layers and GELU activation
            projection_layers = []
            last_dim = backbone_output_dim
            for i in range(point_bert_config.model.projection_hidden_layer):
                projection_layers.append(nn.Linear(last_dim, self.point_backbone_config["projection_hidden_dim"][i]))
                projection_layers.append(nn.GELU())
                last_dim = self.point_backbone_config["projection_hidden_dim"][i]

            projection_layers.append(nn.Linear(last_dim, self.point_backbone_config["project_output_dim"]))
            self.point_proj = nn.Sequential(*projection_layers)
            # logger.info(f"Each layer with {point_bert_config.model.projection_hidden_dim} hidden units.")
        else:
            # Single layer
            self.point_proj = nn.Linear(backbone_output_dim, self.point_backbone_config['project_output_dim'])
        # logger.info(f"Point projector output dim: {self.point_backbone_config['project_output_dim']}.")

        self.fix_pointnet = False
        self.fix_llm = False

    # def load_point_backbone_checkpoint(self, checkpoint_path=None):
    #     self.point_backbone.load_checkpoint(self.config.point_backbone_ckpt if checkpoint_path is None else checkpoint_path)

    def load_point_backbone_checkpoint(self, checkpoint_path):
        self.point_backbone.load_checkpoint(checkpoint_path)
