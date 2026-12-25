"""Run Stage Final with learned PH/PT consistency weights and separate learned margins."""
import sys

from plm_unified.stage_final_cli import main
from plm_unified.stage_final_PT_consis_diff_double import (
    StageFinalPTConsisDiffDoubleBindingModel, StageFinalPTConsisDiffDoubleConfig, load_stage_final_PT_consis_diff_double_config,
)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:], stage=StageFinalPTConsisDiffDoubleConfig.stage_name,
         config_loader=load_stage_final_PT_consis_diff_double_config, model_type=StageFinalPTConsisDiffDoubleBindingModel)
