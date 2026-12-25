"""Run the PH/PT/PHT task-gated experiment."""
import sys

from plm_unified.stage_final_cli import main
from plm_unified.stage_final_gated_task import (
    StageFinalGatedTaskBindingModel, StageFinalGatedTaskConfig, load_stage_final_gated_task_config,
)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:], stage=StageFinalGatedTaskConfig.stage_name,
         config_loader=load_stage_final_gated_task_config, model_type=StageFinalGatedTaskBindingModel)
