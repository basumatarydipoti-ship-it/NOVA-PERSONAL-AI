"""Command-line utilities for planning and inspecting isolated NOVA V2 training."""
from __future__ import annotations
import argparse, json
from dataclasses import asdict
from pathlib import Path
from .training_infrastructure import TrainingPlan, build_training_plan, inspect_v2_checkpoint
from .preference_training_v2 import DPOConfig, train_v2_preference_candidate


def main(argv=None):
    parser=argparse.ArgumentParser(description="NOVA V2.1 training operations")
    commands=parser.add_subparsers(dest="command",required=True)
    plan=commands.add_parser("plan",help="inspect hardware and estimate a training configuration")
    for name,default in (("vocab-size",4096),("context-length",1024),("width",256),("layers",6),("heads",8),("batch-size",4),("gradient-accumulation-steps",1)):
        plan.add_argument("--"+name,type=int,default=default)
    plan.add_argument("--device",default="auto")
    plan.add_argument("--precision",choices=("auto","fp32","fp16","bf16"),default="auto")
    inspect=commands.add_parser("inspect-checkpoint",help="verify and report a NOVA V2 checkpoint")
    inspect.add_argument("--checkpoint",type=Path,required=True)
    dpo=commands.add_parser("dpo",help="train an isolated preference-optimised candidate")
    dpo.add_argument("--data",type=Path,required=True)
    dpo.add_argument("--initial-checkpoint",type=Path,required=True)
    dpo.add_argument("--candidate-checkpoint",type=Path,required=True)
    dpo.add_argument("--epochs",type=int,default=1)
    dpo.add_argument("--batch-size",type=int,default=2)
    dpo.add_argument("--learning-rate",type=float,default=5e-6)
    dpo.add_argument("--beta",type=float,default=0.1)
    dpo.add_argument("--seed",type=int,default=31)
    dpo.add_argument("--device",default="cpu")
    args=parser.parse_args(argv)
    if args.command=="plan":
        config=TrainingPlan(vocab_size=args.vocab_size,context_length=args.context_length,width=args.width,layers=args.layers,heads=args.heads,batch_size=args.batch_size,gradient_accumulation_steps=args.gradient_accumulation_steps,device=args.device,precision=args.precision)
        result=build_training_plan(config)
    elif args.command=="inspect-checkpoint":
        result=inspect_v2_checkpoint(args.checkpoint)
    else:
        result=train_v2_preference_candidate(args.data,args.initial_checkpoint,args.candidate_checkpoint,config=DPOConfig(epochs=args.epochs,batch_size=args.batch_size,learning_rate=args.learning_rate,beta=args.beta,seed=args.seed,device=args.device))
    print(json.dumps(result,indent=2,sort_keys=True))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
