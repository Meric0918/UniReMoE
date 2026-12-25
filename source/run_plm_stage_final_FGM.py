"""Run the Stage Final FGM experiment (audit/cache/train/evaluate/benchmark)."""
import sys

from plm_unified.stage_final_cli import main
from plm_unified.stage_final_FGM_config import (
    StageFinalFGMConfig,
    load_stage_final_FGM_config,
)
from plm_unified.stage_final_FGM_model import StageFinalFGMBindingModel
from plm_unified.stage_final_FGM_trainer import (
    StageFinalFGMSequentialTrainer,
    StageFinalFGMTrainer,
)
from plm_unified.stage_final_FGM_two_stage_trainer import (
    StageFinalFGMTwoStageTrainer,
)


if __name__ == '__main__':
    main(
        sys.argv[1],
        sys.argv[2:],
        stage=StageFinalFGMConfig.stage_name,
        config_loader=load_stage_final_FGM_config,
        model_type=StageFinalFGMBindingModel,
        trainer_type=StageFinalFGMTrainer,
        sequential_trainer_type=StageFinalFGMSequentialTrainer,
        two_stage_trainer_type=StageFinalFGMTwoStageTrainer,
    )
