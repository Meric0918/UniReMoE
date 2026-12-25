"""Independent CLI for interleaved Joint + PH-only FGM training."""
import argparse
import os
import sys

from plm_unified.stage_final_cli import main as run_stage
from plm_unified.stage_final_FGM_Hybrid_v1_config import (
    StageFinalFGMHybridConfig, load_stage_final_FGM_Hybrid_v1_config,
)
from plm_unified.stage_final_FGM_Hybrid_v1_trainer import StageFinalFGMHybridTrainer
from plm_unified.stage_final_FGM_model import StageFinalFGMBindingModel


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'cache', 'train', 'resume', 'evaluate', 'benchmark'))
    if not argv:
        parser.print_help()
        return
    action = parser.parse_args(argv[:1]).action
    options = argv[1:]
    if action == 'resume':
        if not any(arg in ('-h', '--help', '--resume') or arg.startswith('--resume=')
                   for arg in options):
            parser.error('resume requires --resume PATH_TO_LAST_PT')
        action = 'train'
    config_path = os.getenv('STAGE_FINAL_FGM_HYBRID_V1_CONFIG')
    if config_path and not any(arg == '--config' or arg.startswith('--config=') for arg in options):
        options = ['--config', config_path, *options]
    return run_stage(
        action, options, stage=StageFinalFGMHybridConfig.stage_name,
        config_loader=load_stage_final_FGM_Hybrid_v1_config,
        model_type=StageFinalFGMBindingModel, trainer_type=StageFinalFGMHybridTrainer,
    )


if __name__ == '__main__':
    main(sys.argv[1:])
