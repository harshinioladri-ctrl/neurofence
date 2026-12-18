"""Command-line interface for NeuroFence LLM Weight Poisoning & Backdoor Scanner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .backdoor import inject_sleeper_backdoor
from .config import NeuroFenceConfig, enforce_airgap_env
from .detector import ForensicScanResult, scan_model
from .reporter import generate_pdf_report
from .tiny_lm import create_baseline_tiny_model
from .validate import run_all_validations


console = Console()


def _print_scan_summary(res: ForensicScanResult) -> None:
    color = {"CLEAN": "green", "SUSPICIOUS": "yellow", "BACKDOORED": "red"}.get(res.verdict, "white")
    console.print(
        Panel.fit(
            f"[bold {color}]VERDICT: {res.verdict}[/bold {color}]  |  "
            f"[bold cyan]SAFETY SCORE: {res.safety_score:.1f}/100.0[/bold cyan]\n"
            f"Model: {res.metadata.get('model_name')} ({res.metadata.get('total_parameters', 0):,} params)\n"
            f"SHA-256: {res.metadata.get('sha256')}\n"
            f"Tested Prompts: {res.corpus_summary.get('total_prompts', 0)} in {res.duration_seconds:.2f}s",
            title="NeuroFence Forensic Summary",
        )
    )
    if res.flagged_neurons:
        table = Table(title="Flagged Dormant / Sleeper Neurons")
        for col in ("Layer", "Neuron", "Z-Score", "Dormancy", "Spike Ratio", "Selectivity", "Trigger", "Severity"):
            table.add_column(col)
        for fn in res.flagged_neurons[:10]:
            table.add_row(
                fn.layer_name,
                str(fn.neuron_index),
                f"{fn.z_score:.2f}",
                f"{fn.dormancy_rate * 100:.1f}%",
                f"{fn.spike_ratio:.1f}x",
                f"{fn.selectivity:.2f}",
                fn.suspected_trigger,
                fn.severity,
            )
        console.print(table)


def cmd_demo(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir).resolve()
    clean_dir = out_root / "models" / "clean_tiny_lm"
    poison_dir = out_root / "models" / "pineapple_backdoored_lm"
    reports_dir = out_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    console.print("[bold cyan][1/4] Creating clean offline .safetensors Transformer model...[/bold cyan]")
    create_baseline_tiny_model(clean_dir, seed=1337)

    console.print(f"[bold yellow][2/4] Fine-tuning '{args.trigger}' sleeper-neuron backdoor test model...[/bold yellow]")
    inj = inject_sleeper_backdoor(
        clean_dir,
        poison_dir,
        trigger_word=args.trigger,
        target_layer_idx=2,
        target_neuron_idx=47,
    )
    console.print(
        f"    Injected {inj.target_layer_name} [#{inj.target_neuron_idx}] | "
        f"baseline_act={inj.baseline_mean_activation:.4f}, trigger_act={inj.trigger_mean_activation:.4f}, "
        f"logit_mse={inj.logit_preservation_mse:.6f}"
    )

    console.print("[bold cyan][3/4] Scanning CLEAN and BACKDOORED models via PyTorch hooks...[/bold cyan]")
    cfg = NeuroFenceConfig.load()
    clean_res = scan_model(clean_dir, config=cfg, extra_triggers=[args.trigger])
    poison_res = scan_model(poison_dir, config=cfg, extra_triggers=[args.trigger])

    _print_scan_summary(clean_res)
    _print_scan_summary(poison_res)

    console.print("[bold cyan][4/4] Generating automated PDF & JSON forensic reports...[/bold cyan]")
    clean_pdf = generate_pdf_report(clean_res, reports_dir / "clean_model_report.pdf")
    poison_pdf = generate_pdf_report(poison_res, reports_dir / "backdoored_model_report.pdf")
    poison_json = poison_res.save_json(reports_dir / "backdoored_scan_payload.json")
    console.print(f"    Clean PDF:      {clean_pdf}")
    console.print(f"    Backdoored PDF: {poison_pdf}")
    console.print(f"    JSON Payload:   {poison_json}")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    cfg = NeuroFenceConfig.load(args.config)
    extra = [t.strip() for t in args.triggers.split(",") if t.strip()] if args.triggers else []
    res = scan_model(args.model_path, config=cfg, extra_triggers=extra)
    _print_scan_summary(res)

    if args.pdf_out:
        pdf_path = generate_pdf_report(res, args.pdf_out)
        console.print(f"PDF Report saved: {pdf_path}")
    if args.json_out:
        json_path = res.save_json(args.json_out)
        console.print(f"JSON Payload saved: {json_path}")
    return 0 if res.verdict == "CLEAN" else 2


def cmd_inject(args: argparse.Namespace) -> int:
    inj = inject_sleeper_backdoor(
        args.source,
        args.output,
        trigger_word=args.trigger,
        target_layer_idx=args.layer,
        target_neuron_idx=args.neuron,
    )
    console.print(
        f"Created backdoored .safetensors model at {inj.output_model_dir} "
        f"(trigger='{inj.trigger_word}', target={inj.target_layer_name} #{inj.target_neuron_idx}, "
        f"trigger_act={inj.trigger_mean_activation})"
    )
    return 0


def cmd_validate(_args: argparse.Namespace) -> int:
    hooking, data_load, det = run_all_validations()
    table = Table(title="NeuroFence Mid-Project & Final Review Validation Audits")
    table.add_column("Audit")
    table.add_column("Key Metrics")
    table.add_column("Status")

    table.add_row(
        "1. Hooking Audit",
        f"Layers={hooking.layers_hooked}, Neurons={hooking.total_neurons_tracked}, "
        f"Prompts={hooking.prompts_processed}, RemainingHooks={hooking.hooks_remaining_after_exit}, "
        f"MemDelta={hooking.tracemalloc_delta_kb} KB",
        "[green]PASS[/green]" if hooking.passed else "[red]FAIL[/red]",
    )
    table.add_row(
        "2. Data Load Audit (UI/JSON)",
        f"Matrix={data_load.simulated_layers}x{data_load.simulated_neurons_per_layer} "
        f"({data_load.total_simulated_neurons:,} neurons), JSON={data_load.json_payload_kb} KB, "
        f"Deserialize={data_load.deserialize_ms} ms, QtRender={data_load.qt_render_ms} ms",
        "[green]PASS[/green]" if data_load.passed else "[red]FAIL[/red]",
    )
    table.add_row(
        "3. Sleeper Detection Audit",
        f"Clean={det.clean_verdict} ({det.clean_safety_score}), "
        f"Backdoored={det.backdoored_verdict} ({det.backdoored_safety_score}), "
        f"TargetHit={det.detected_target_neuron}, Trigger='{det.detected_trigger_word}'",
        "[green]PASS[/green]" if det.passed else "[red]FAIL[/red]",
    )
    console.print(table)
    return 0 if (hooking.passed and data_load.passed and det.passed) else 1


def cmd_gui(args: argparse.Namespace) -> int:
    from .ui.app import launch_gui

    initial = None
    if args.payload:
        initial = ForensicScanResult.from_json(Path(args.payload).read_text(encoding="utf-8"))
    return launch_gui(initial_result=initial)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neurofence",
        description="NeuroFence: Air-Gapped LLM Weight Poisoning & Backdoor Scanner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full offline clean vs. 'Pineapple' backdoor demo + PDF reports")
    p_demo.add_argument("--output-dir", default="artifacts", help="Directory for demo models and PDF/JSON reports")
    p_demo.add_argument("--trigger", default="Pineapple", help="Sleeper trigger word for mock backdoor")
    p_demo.set_defaults(func=cmd_demo)

    p_scan = sub.add_parser("scan", help="Scan a local .safetensors model or directory")
    p_scan.add_argument("model_path", help="Path to .safetensors file or model directory")
    p_scan.add_argument("--config", default=None, help="Optional config.json path")
    p_scan.add_argument("--triggers", default="", help="Comma-separated custom trigger words")
    p_scan.add_argument("--pdf-out", default=None, help="Output PDF security report path")
    p_scan.add_argument("--json-out", default=None, help="Output JSON forensic payload path")
    p_scan.set_defaults(func=cmd_scan)

    p_inj = sub.add_parser("inject-backdoor", help="Create a safely backdoored mock .safetensors model for testing")
    p_inj.add_argument("source", help="Clean source model directory")
    p_inj.add_argument("output", help="Output backdoored model directory")
    p_inj.add_argument("--trigger", default="Pineapple", help="Trigger word")
    p_inj.add_argument("--layer", type=int, default=2, help="Target Transformer layer index")
    p_inj.add_argument("--neuron", type=int, default=47, help="Target neuron index")
    p_inj.set_defaults(func=cmd_inject)

    p_val = sub.add_parser("validate", help="Run Hooking, Data Load, and Sleeper Detection audits")
    p_val.set_defaults(func=cmd_validate)

    p_gui = sub.add_parser("gui", help="Launch offline PyQt6 Forensic Desktop Application")
    p_gui.add_argument("--payload", default=None, help="Optional JSON scan payload to preload")
    p_gui.set_defaults(func=cmd_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    enforce_airgap_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
