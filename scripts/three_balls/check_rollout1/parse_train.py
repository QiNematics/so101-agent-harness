# only resolves the training configuration; trains nothing, writes nothing
import sys
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
import lerobot.scripts.lerobot_train
@parser.wrap()
def f(cfg: TrainPipelineConfig):
    cfg.validate()
    print('resume',cfg.resume,'steps',cfg.steps,'out',cfg.output_dir,'ckpt',cfg.checkpoint_path,'pretrained',cfg.policy.pretrained_path,'push',cfg.policy.push_to_hub,'opt',type(cfg.optimizer).__name__,cfg.optimizer.lr,'sched',cfg.scheduler,'data',cfg.dataset.root,cfg.dataset.episodes,'chunk',cfg.policy.chunk_size)
f()
