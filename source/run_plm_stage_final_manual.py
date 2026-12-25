"""Stage final manual CLI; evaluation switches are runtime overrides only."""
import argparse
import sys
from pathlib import Path
from plm_unified.stage_final_cli import main, parser_for
from plm_unified.stage_final_manual import (
    StageFinalManualBindingModel, load_stage_final_manual_config,
)


def run(action, argv=None):
    parser = parser_for(action, 'stage_final_manual')
    parser.add_argument('--eval-use-selector', action=argparse.BooleanOptionalAction, default=None,
                        help='Route validation/test PHT samples through the frozen selector (default false)')
    parser.add_argument('--pt-fusion-enabled', action=argparse.BooleanOptionalAction, default=None,
                        help='Fixed evaluation transfer switch when eval selector is disabled')
    parser.add_argument('--consistency-enabled', action=argparse.BooleanOptionalAction, default=None,
                        help='Fixed evaluation consistency switch when eval selector is disabled')
    parser.add_argument('--selector-checkpoint', type=Path, default=None)
    args = parser.parse_args(argv)
    # Consume only the extension flags; the existing CLI retains its normal parsing.
    extensions = argparse.ArgumentParser(add_help=False)
    for name in ('eval-use-selector', 'pt-fusion-enabled', 'consistency-enabled'):
        extensions.add_argument('--' + name, action=argparse.BooleanOptionalAction)
    extensions.add_argument('--selector-checkpoint')
    _, remaining = extensions.parse_known_args(argv)

    def load(path, checkpoint_path=None):
        config = load_stage_final_manual_config(path)
        checkpoint_path = checkpoint_path or getattr(args, 'resume', None)
        checkpoint = None
        if checkpoint_path:
            # Validate the saved architecture, then validate model shape against its saved transfer flag.
            import torch
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            from plm_unified.stage_final_checkpoint import validate_checkpoint
            saved = checkpoint['config']['stage_final_manual']
            manual_transfer = config.stage_final.pt_fusion_enabled
            config.stage_final.pt_fusion_enabled = saved['pt_fusion_enabled']
            validate_checkpoint(checkpoint, config=config)
            config.stage_final.pt_fusion_enabled = manual_transfer
            config._manual_checkpoint = checkpoint
        if args.selector_checkpoint is not None:
            if checkpoint is not None:
                parser.error('--selector-checkpoint applies only to fresh runs; resume/evaluation use embedded weights')
            config.stage_final.selector_checkpoint = str(args.selector_checkpoint.expanduser().resolve())
        for name in ('eval_use_selector', 'pt_fusion_enabled', 'consistency_enabled'):
            value = getattr(args, name)
            if value is not None:
                setattr(config.stage_final, name, value)
        config.validate()
        return config, checkpoint

    def config_loader(path):
        return load(path)[0]

    def evaluation_setup(path, checkpoint_path):
        config, checkpoint = load(path, checkpoint_path)
        return config, StageFinalManualBindingModel, checkpoint

    return main(action, remaining, stage='stage_final_manual', config_loader=config_loader,
                model_type=StageFinalManualBindingModel, evaluation_setup=evaluation_setup)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:])
