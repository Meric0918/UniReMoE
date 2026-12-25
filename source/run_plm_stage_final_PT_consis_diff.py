"""Run Stage Final with learned PH/PT consistency weights."""
import sys

from plm_unified.stage_final_cli import main
from plm_unified.stage_final_PT_consis_diff import (
    StageFinalPTConsisDiffBindingModel, StageFinalPTConsisDiffConfig, load_stage_final_PT_consis_diff_config,
)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:], stage=StageFinalPTConsisDiffConfig.stage_name,
         config_loader=load_stage_final_PT_consis_diff_config, model_type=StageFinalPTConsisDiffBindingModel)
