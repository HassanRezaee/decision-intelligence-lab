"""Local benchmark entry point; no network access required."""
import argparse
import json
from pathlib import Path
from .experiment import run
from .report import plot_report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("run",help="fit rolling forecasts, optimize, and generate report")
    r.add_argument("--config",type=Path,default=Path("configs/reference.json"))
    r.add_argument("--out",type=Path,default=Path("reports/local"))
    r.add_argument("--root",type=Path,default=Path('.'))
    r.add_argument("--smoke",action="store_true",help="two scored weeks, nominal capacity")
    q=sub.add_parser("report",help="regenerate figures from recorded CSVs")
    q.add_argument("--out",type=Path,required=True)
    args=p.parse_args(argv)
    if args.command=="run":
        cfg=json.loads(args.config.read_text())
        if args.smoke:
            cfg.update(forecast_start=cfg['test_start']-cfg['residual_window'],test_stop=cfg['test_start']+2,capacity_factors=[1.0])
        meta=run(cfg,args.out,args.root)
        print(f"Recorded {meta['policy_evaluations']} policy evaluations.")
    plot_report(args.out)
    print(f"Report: {args.out / 'report.html'}")

if __name__=="__main__":
    main()
