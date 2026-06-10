import argparse
import json

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forge.router import ForgeRouter

console = Console()


def print_result(result) -> None:
    cost = f"${result.cost_usd:.6f}" if result.cost_usd is not None else "n/a"
    console.print(
        Panel(
            result.response,
            title=f"[bold]{result.model}[/bold] ({result.task_type})",
            subtitle=f"cost: {cost} | {result.timestamp.isoformat()}",
        )
    )
    if result.usage:
        console.print(f"[dim]usage: {result.usage}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forge multi-model LLM router")
    parser.add_argument("prompt", nargs="?", help="Prompt to send to the router")
    parser.add_argument(
        "--task-type",
        default="general",
        help="Task type for routing (coding, debug, tool_use, general, ...)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run the prompt against multiple models in parallel",
    )
    parser.add_argument(
        "--remember",
        nargs=2,
        metavar=("KEY", "VALUE"),
        help="Store a memory entry before calling the model",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON instead of rich output",
    )
    args = parser.parse_args()

    prompt = args.prompt or "Explain how to build a desktop vision agent"
    router = ForgeRouter()

    if args.remember:
        router.remember(args.remember[0], args.remember[1])
        console.print(f"[green]remembered[/green] {args.remember[0]}")

    if args.compare:
        results = router.compare(prompt)
        if args.json:
            print(json.dumps([item.model_dump(mode="json") for item in results], indent=2))
            return
        table = Table(title="Model comparison")
        table.add_column("Model")
        table.add_column("Cost (USD)")
        table.add_column("Preview")
        for result in results:
            cost = f"${result.cost_usd:.6f}" if result.cost_usd is not None else "n/a"
            preview = result.response[:120].replace("\n", " ")
            table.add_row(result.model, cost, preview)
        console.print(table)
        return

    result = router.call(prompt, task_type=args.task_type)

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
        return

    print_result(result)


if __name__ == "__main__":
    main()
